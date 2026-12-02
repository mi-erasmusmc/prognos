"""Numeric kernels for evaluating predicted risks.

Every kernel takes optional frequency weights, so that a bootstrap sample is a weight
vector (how many times each row was drawn) instead of a copy of the data. A metric that
is undefined for the data is returned as NaN together with a reason in plain words.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from prognos._engine.native import native_module

__all__ = [
    "BINARY_METRICS",
    "CURVE_GRID",
    "HORIZON_METRICS",
    "SMOOTHED_METRICS",
    "SURVIVAL_SCALARS",
    "THRESHOLD_GRID",
    "BinaryKernel",
    "SmoothedCalibration",
    "SurvivalKernel",
    "adjusted_risk",
    "bootstrap_counts",
    "calibration_by_risk_group",
    "censoring_curves",
    "kaplan_meier_risk",
    "percentile_interval",
    "survival_calibration_by_risk_group",
    "survival_threshold_table",
    "threshold_table",
    "wilson_interval",
]

BINARY_METRICS: tuple[str, ...] = (
    "auroc",
    "auprc",
    "brier",
    "brier_scaled",
    "observed_minus_expected",
    "calibration_in_the_large",
    "calibration_slope",
    "observed_expected_ratio",
    "log_loss",
)
"""The binary metrics computed by `BinaryKernel.metrics`, in its output order."""

THRESHOLD_GRID: NDArray[np.float64] = np.round(np.arange(1, 100) / 100, 2)
"""The fixed risk thresholds of the threshold table: 0.01 to 0.99 by 0.01."""

SMOOTHED_METRICS: tuple[str, ...] = ("ici", "e50", "e90")
"""The metrics computed by `SmoothedCalibration.estimate`, in its output order."""

SURVIVAL_SCALARS: tuple[str, ...] = ("c_index", "c_index_uno", "integrated_brier")
"""The survival metrics that are not at a horizon, first in `SurvivalKernel.metrics`."""

HORIZON_METRICS: tuple[str, ...] = (
    "auc_at_horizon",
    "brier",
    "brier_scaled",
    "observed_minus_expected",
    "calibration_in_the_large",
    "calibration_slope",
    "observed_expected_ratio",
)
"""The survival metrics at each horizon, in the order of `SurvivalKernel.metrics`."""

CURVE_GRID: NDArray[np.float64] = np.round(np.arange(0, 101) / 100, 2)
"""The fixed risks at which the smoothed calibration curve is given: 0 to 1 by 0.01."""

_LOESS_SPAN = 0.75
_MAX_POINTS = 1000
_BINS = 500
_RISK_CLIP = 1e-12
"""Risks are clipped this far from 0 and 1 before their logit is taken."""
_MAX_ITERATIONS = 50
_TOLERANCE = 1e-10
# A bootstrap fit stops once a Newton step is this small (relative): the error left
# is of the order of its square (about 1e-5), far below the spread of the bootstrap.
_ACCEPT_STEP = 3e-3
_MAX_COEFFICIENT = 1e6
# Step halving: a Newton step that lowers the log-likelihood is halved, at most this often.
_MAX_HALVINGS = 40


@dataclass(frozen=True, slots=True)
class _Fit:
    """A logistic recalibration fit: coefficients, or NaN and a reason."""

    intercept: float
    slope: float
    reason: str | None


def _expit(eta: NDArray[np.float64]) -> NDArray[np.float64]:
    with np.errstate(over="ignore"):
        result: NDArray[np.float64] = 1.0 / (1.0 + np.exp(-eta))
    return result


def _dot(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    # Single-threaded SIMD inner product: OpenBLAS 1D ddot spawns all worker threads
    # on medium vectors (e.g. 73k elements), causing severe barrier overhead inside
    # bootstrap loops; einsum avoids the BLAS thread pool portably.
    return float(np.einsum("i,i->", a, b))


def adjusted_risk(
    risk: NDArray[np.float64],
    intercept: float,
    slope: float,
    *,
    scale: Literal["logit", "cloglog"] = "logit",
    reference: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Return risks after a recalibration: ``intercept + slope * transform(risk)``, back as a risk.

    The one definition of what a recalibration does to a risk, used when a recalibrated
    model predicts and when ``recalibrate`` estimates its performance. Risks are clipped
    away from 0 and 1 by ``1e-12``, moved to the logit scale (binary models) or the
    complementary log-log scale (survival models), adjusted, and moved back.

    When ``reference`` is given with ``scale="cloglog"``, ``slope`` rescales only the
    person-level prognostic index at the reference horizon, keeping the baseline hazard
    shape proportional and risks monotone across horizons:
    ``intercept + cloglog(risk) + (slope - 1) * cloglog(reference)``, with exact zeros
    in ``risk`` preserved as ``0.0``.

    A risk of exactly 0 or 1 has no logit: the clip gives it one of about -27.6 or
    27.6, which is a choice, not data. A slope is therefore never fitted on such risks
    (``recalibrate`` refuses ``method="slope"`` when any validation risk is within
    ``1e-12`` of 0 or 1, and the calibration slope and intercept metrics have no value
    then). An intercept-only adjustment is safe: it keeps such a risk within a factor
    ``exp(intercept)`` of the clip, practically 0 or 1. A recalibrated model applied
    to new data where a risk is 0 or 1 still gives ``expit(intercept + slope *
    (+-27.6))``, which for a slope other than 1 depends on the clip.
    """
    raw = np.asarray(risk, dtype=np.float64)
    clipped = np.clip(raw, _RISK_CLIP, 1.0 - _RISK_CLIP)
    if scale == "logit":
        if reference is not None:
            raise ValueError("reference is only supported with scale='cloglog'.")
        return _expit(intercept + slope * (np.log(clipped) - np.log1p(-clipped)))
    if reference is not None:
        ref = np.asarray(reference, dtype=np.float64)
        if raw.ndim == 2 and ref.ndim == 1:
            ref = ref[:, None]
        ref_clipped = np.clip(ref, _RISK_CLIP, 1.0 - _RISK_CLIP)
        c_t = np.log(-np.log1p(-clipped))
        c_ref = np.log(-np.log1p(-ref_clipped))
        eta = intercept + c_t + (slope - 1.0) * c_ref
        out = np.asarray(-np.expm1(-np.exp(np.minimum(eta, 700.0))), dtype=np.float64)
        return np.where(raw <= 0.0, 0.0, out)
    eta = intercept + slope * np.log(-np.log1p(-clipped))
    return np.asarray(-np.expm1(-np.exp(np.minimum(eta, 700.0))), dtype=np.float64)


_BINARY_ONE_CLASS = {
    2: "There are no entries with the outcome.",
    3: "Every entry has the outcome.",
}
_SMOOTHED_REASONS = {
    1: "There are no entries to evaluate.",
    21: "A smoothed curve needs at least three distinct risks.",
    22: "The smoothed calibration curve could not be fitted.",
}
_EMPTY_ROWS_3 = np.zeros((3, 0), dtype=np.float64)
_EMPTY_ROWS_6 = np.zeros((6, 0), dtype=np.float64)


def _argsort_f64_stable(risk: NDArray[np.float64]) -> NDArray[np.int32 | np.intp]:
    """Stable ascending argsort matching ``np.argsort(risk, kind='stable')``."""
    if (
        risk.size >= 4_096
        and (native := native_module()) is not None
        and hasattr(native, "argsort_f64_stable")
    ):
        return np.asarray(native.argsort_f64_stable(np.ascontiguousarray(risk, dtype=np.float64)))
    idx_dtype: type[np.int32] | type[np.intp] = np.int32 if risk.size < 2**31 - 1 else np.intp
    return np.argsort(risk, kind="stable").astype(idx_dtype, copy=False)


def _decile_cuts_from_sorted(
    risk: NDArray[np.float64],
    order: NDArray[np.int32 | np.intp] | None = None,
) -> NDArray[np.float64]:
    """Return 10th..90th linear quantiles from sorted risks (or risks + sort order)."""
    n = risk.size
    v = (np.arange(1, 10, dtype=np.float64) / 10.0) * (n - 1)
    lo = np.floor(v).astype(np.intp)
    hi = np.ceil(v).astype(np.intp)
    g = v - lo
    if order is None:
        a = risk[lo]
        b = risk[hi]
    else:
        a = risk[order[lo]]
        b = risk[order[hi]]
    return np.where(g >= 0.5, b - (b - a) * (1.0 - g), a + (b - a) * g)


def _decode_binary_reasons(codes: NDArray[np.uint8], extreme_why: str) -> dict[str, str]:
    reasons: dict[str, str] = {}
    for idx in range(min(codes.size, len(BINARY_METRICS))):
        name = BINARY_METRICS[idx]
        code = int(codes[idx])
        if code == 0:
            continue
        if code == 1:
            reasons[name] = "There are no entries to evaluate."
        elif code in (2, 3):
            reasons[name] = _BINARY_ONE_CLASS[code]
        elif code == 4:
            reasons[name] = "Every entry has the same risk, so entries cannot be ranked."
        elif code == 5:
            reasons[name] = "Every entry has the same risk, so the slope cannot be estimated."
        elif code == 6:
            reasons[name] = "Every risk is 0, so no outcomes are expected."
        elif code == 7:
            one_cls = _BINARY_ONE_CLASS.get(int(codes[0]), "")
            reasons[name] = (
                f"{one_cls} The Brier score of the mean risk is 0, so it cannot be scaled."
            )
        elif code == 8:
            one_cls = _BINARY_ONE_CLASS.get(int(codes[0]), "")
            reasons[name] = f"{one_cls} A logistic recalibration has no finite solution."
        elif code in (9, 10):
            reasons[name] = extreme_why
        elif code in (11, 13):
            reasons[name] = "The logistic recalibration did not converge."
        elif code == 12:
            reasons[name] = (
                "The logistic recalibration did not converge: one risk threshold "
                "separates the entries with the outcome from those without it, so the "
                "slope has no finite value."
            )
    return reasons


def _decode_survival_reasons(
    codes: NDArray[np.uint8],
    horizons: tuple[int, ...],
    missing_day: int,
    smoothed: bool,
) -> dict[int, str]:
    reasons: dict[int, str] = {}
    n_h = len(horizons)
    per = len(HORIZON_METRICS)
    smoothed_base = len(SURVIVAL_SCALARS) + n_h * per
    last = horizons[-1]

    if int(codes[0]) == 1:
        for j in range(codes.size):
            reasons[j] = "There are no entries to evaluate."
        return reasons

    for j in (0, 1):
        code = int(codes[j])
        if code == 14:
            reasons[j] = (
                f"Every entry has the same risk by day {last}, so entries cannot be ranked."
            )
        elif code == 15:
            reasons[j] = (
                f"No entry has the outcome by day {last} at risk, so no pair can be compared."
            )
        elif code == 16:
            reasons[j] = (
                f"No entry with the outcome by day {last} at risk has another entry "
                "followed longer, so no pair can be compared."
            )

    ibs_code = int(codes[2])
    if ibs_code == 17:
        reasons[2] = (
            "These predictions carry no grid of days at risk, so the Brier score "
            "cannot be integrated."
        )
    elif ibs_code == 18:
        reasons[2] = (
            "The grid of these predictions has one day; integrating the Brier score "
            "needs at least two."
        )
    elif ibs_code == 19:
        reasons[2] = (
            f"Nobody among these entries is followed to day {missing_day} at risk, "
            "a day of the grid, so the Brier score cannot be integrated."
        )

    for k, h in enumerate(horizons):
        base = len(SURVIVAL_SCALARS) + k * per
        auc_code = int(codes[base])
        one_class = (
            f"No entry has the outcome by day {h} at risk."
            if auc_code == 2
            else (
                f"Every entry followed to day {h} at risk has the outcome by then."
                if auc_code == 3
                else None
            )
        )
        for j in range(per):
            code = int(codes[base + j])
            if code == 0:
                continue
            pos = base + j
            if code == 20:
                reasons[pos] = (
                    f"Nobody among these entries is followed to day {h} at risk, so "
                    "nothing can be estimated at this horizon."
                )
            elif code in (2, 3):
                assert one_class is not None
                reasons[pos] = one_class
            elif code == 4:
                reasons[pos] = (
                    f"Every entry has the same risk by day {h}, so entries cannot be ranked."
                )
            elif code == 5:
                reasons[pos] = (
                    f"Every entry has the same risk by day {h}, so the slope cannot be estimated."
                )
            elif code == 6:
                reasons[pos] = f"Every risk by day {h} is 0, so no outcomes are expected."
            elif code == 7:
                reasons[pos] = (
                    f"{one_class or 'The Kaplan-Meier risk is 0 or 1.'} The Brier score of the "
                    "Kaplan-Meier risk is 0, so it cannot be scaled."
                )
            elif code == 8:
                reasons[pos] = (
                    f"{one_class} A complementary log-log recalibration has no finite solution."
                )
            elif code in (9, 10):
                many = "Every entry has" if code == 10 else "Some entries have"
                reasons[pos] = (
                    f"{many} a risk of exactly 0 or 1 (within 1e-12) by day {h}, which has no "
                    "complementary log-log; a calibration fit would depend on where such risks "
                    "are clipped rather than on the data."
                )
            elif code in (11, 13):
                reasons[pos] = "The complementary log-log recalibration did not converge."
            elif code == 12:
                reasons[pos] = (
                    "The complementary log-log recalibration did not converge: one risk "
                    "threshold separates the entries with the outcome from those without it, "
                    "so the slope has no finite value."
                )
        if smoothed:
            for j in range(3):
                pos = smoothed_base + 3 * k + j
                code = int(codes[pos])
                if code == 0:
                    continue
                if code == 20:
                    reasons[pos] = (
                        f"Nobody among these entries is followed to day {h} at risk, so "
                        "nothing can be estimated at this horizon."
                    )
                elif code in _SMOOTHED_REASONS:
                    reasons[pos] = _SMOOTHED_REASONS[code]
    return reasons


class BinaryKernel:
    """The binary battery for one set of rows, prepared for repeated weighted calls.

    The rows are sorted by risk once, ties are grouped once, and the recalibration
    model is fitted once. Every metric except the two areas is then a linear function
    of the weights, or one Newton step away from one, so each bootstrap sample is a
    single matrix-vector product plus a few cumulative sums. A bootstrap sample is given
    as the number of times each person was drawn; the kernel maps people to its rows.

    Args:
        risk: Predicted risks between 0 and 1, shape ``(n,)``.
        outcome: Observed outcomes, shape ``(n,)``.
        person_index: For each row, its person's position in the per-person counts
            passed to `metrics`. Defaults to one person per row.
    """

    __slots__ = (
        "_extreme",
        "_has_ties",
        "_intercept",
        "_linear",
        "_logloss",
        "_person",
        "_risk",
        "_risk_g",
        "_slope",
        "_starts",
        "_step0_cache",
        "_x",
        "_x2",
        "_x2_g",
        "_x_g",
        "_y",
    )

    def __init__(
        self,
        risk: NDArray[np.float64],
        outcome: NDArray[np.bool_],
        person_index: NDArray[np.int32 | np.intp] | None = None,
    ) -> None:
        risk = np.asarray(risk, dtype=np.float64)
        order = _argsort_f64_stable(risk)
        self._risk = risk[order]
        self._y = np.asarray(outcome, dtype=np.float64)[order]
        idx_dtype: type[np.int32] | type[np.intp] = np.int32 if risk.size < 2**31 - 1 else np.intp
        if person_index is None:
            self._person: NDArray[np.int32 | np.intp] = order.astype(idx_dtype, copy=False)
        else:
            p_ord = np.asarray(person_index, dtype=np.intp)[order]
            p_dtype: type[np.int32] | type[np.intp] = (
                np.int32 if (p_ord.size == 0 or int(np.max(p_ord)) < 2**31 - 1) else np.intp
            )
            self._person = p_ord.astype(p_dtype, copy=False)
        p15 = np.clip(self._risk, 1e-15, 1.0 - 1e-15)
        self._logloss = -(self._y * np.log(p15) + (1.0 - self._y) * np.log1p(-p15))
        clipped = np.clip(self._risk, _RISK_CLIP, 1.0 - _RISK_CLIP)
        self._x = np.log(clipped) - np.log1p(-clipped)
        self._x2 = self._x**2
        # Rows whose risk is at or beyond the clip: their logit is the clip's, not theirs.
        self._extreme = int(
            np.count_nonzero((self._risk <= _RISK_CLIP) | (self._risk >= 1.0 - _RISK_CLIP))
        )
        if risk.size:
            new_group = np.empty(risk.size, dtype=bool)
            new_group[0] = True
            np.not_equal(self._risk[1:], self._risk[:-1], out=new_group[1:])
            self._starts: NDArray[np.int32 | np.intp] = np.flatnonzero(new_group).astype(
                idx_dtype, copy=False
            )
        else:
            self._starts = np.zeros(0, dtype=idx_dtype)
        self._has_ties = self._starts.size < risk.size
        if self._has_ties:
            self._risk_g = self._risk[self._starts]
            self._x_g = self._x[self._starts]
            self._x2_g = self._x2[self._starts]
        else:
            self._risk_g = self._risk
            self._x_g = self._x
            self._x2_g = self._x2
        # The recalibration fits start from the calibrated model; the unweighted call
        # replaces these with the fitted coefficients. Both `_linear` (pure-Python fallback
        # only) and `_step0_cache` are built lazily so native paths skip unused allocations.
        self._intercept = 0.0
        self._slope = (0.0, 1.0)
        self._linear: NDArray[np.float64] | None = None
        self._step0_cache: (
            tuple[
                NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]
            ]
            | None
        ) = None

    def _ensure_step0_cache(
        self,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        if self._step0_cache is None:
            self._step0_cache = self._build_step0_cache()
        return self._step0_cache

    def _build_step0_cache(
        self,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        if (native := native_module()) is not None and hasattr(native, "build_binary_step0_cache"):
            return native.build_binary_step0_cache(
                self._x_g, self._intercept, self._slope[0], self._slope[1]
            )
        x = self._x_g
        eta_i = self._intercept + x
        l1p_i = np.logaddexp(0.0, eta_i)
        p_i = np.exp(eta_i - l1p_i)
        a, b = self._slope
        eta_s = a + b * x
        l1p_s = np.logaddexp(0.0, eta_s)
        p_s = np.exp(eta_s - l1p_s)
        return l1p_i, p_i, l1p_s, p_s

    def _linear_rows(self) -> NDArray[np.float64]:
        """Rows whose weighted sums give every linear statistic, at the current start.

        In order: 1, y, risk, (risk - y)^2, then for the intercept fit the residual
        y - p and the variance p(1 - p), then for the slope fit the residual r, r x,
        the variance v, v x and v x^2, where x is the logit of the risk, and last the
        log-likelihood terms of the two fits at their start.
        """
        x, y = self._x, self._y
        eta_i = self._intercept + x
        p_i = _expit(eta_i)
        a, b = self._slope
        eta_s = a + b * x
        p_s = _expit(eta_s)
        r_s = y - p_s
        v_s = p_s * (1.0 - p_s)
        return np.stack(
            [
                np.ones_like(y),
                y,
                self._risk,
                (self._risk - y) ** 2,
                y - p_i,
                p_i * (1.0 - p_i),
                r_s,
                r_s * x,
                v_s,
                v_s * x,
                v_s * self._x2,
                y * eta_i - np.logaddexp(0.0, eta_i),
                y * eta_s - np.logaddexp(0.0, eta_s),
            ]
        )

    @property
    def n(self) -> int:
        """The number of rows."""
        return int(self._risk.size)

    def _native_spec(self) -> tuple[Any, ...]:
        """Return kernel arrays and scalar starts for batched native bootstrap."""
        l1p_i_g, p_i_g, l1p_s_g, p_s_g = self._ensure_step0_cache()
        return (
            self._person,
            self._risk,
            self._y,
            self._x,
            self._x2,
            self._risk_g,
            self._x_g,
            self._x2_g,
            self._starts,
            l1p_i_g,
            p_i_g,
            l1p_s_g,
            p_s_g,
            self._has_ties,
            self._extreme,
            self._intercept,
            self._slope[0],
            self._slope[1],
            self._logloss,
        )

    def metrics(
        self, counts: NDArray[np.float64] | None = None
    ) -> tuple[NDArray[np.float64], dict[str, str]]:
        """Return the binary battery, NaN where undefined, and the reasons.

        The unweighted call (the point estimate) should come first: it stores the
        recalibration fits that bootstrap calls start from. Weighted calls change
        nothing, so they may run in parallel threads.

        Args:
            counts: How many times each person was drawn, or ``None`` for the data as
                they are.

        Returns:
            The metrics in the order of `BINARY_METRICS`, and a reason for each
            metric that is NaN.
        """
        values = np.full(len(BINARY_METRICS), np.nan)
        reasons: dict[str, str] = {}
        if (
            counts is None
            and (native := native_module()) is not None
            and hasattr(native, "binary_point_metrics")
        ):
            out_values, codes, fit_i, fit_sa, fit_sb = native.binary_point_metrics(
                self._risk,
                self._y,
                self._x_g,
                self._starts,
                self._logloss,
                self._has_ties,
                self._extreme,
            )
            self._intercept = float(fit_i)
            self._slope = (float(fit_sa), float(fit_sb))
            self._linear = None
            self._step0_cache = None
            extreme_why = self.extreme_reason() if self._extreme else ""
            return out_values, _decode_binary_reasons(codes, extreme_why)
        if counts is not None and (native := native_module()) is not None:
            counts_arr = np.ascontiguousarray(counts, dtype=np.float64)
            l1p_i_g, p_i_g, l1p_s_g, p_s_g = self._ensure_step0_cache()
            out_values, codes = native.binary_metrics_weighted(
                counts_arr,
                self._person,
                self._risk,
                self._y,
                self._x,
                self._x2,
                self._risk_g,
                self._x_g,
                self._x2_g,
                self._starts,
                l1p_i_g,
                p_i_g,
                l1p_s_g,
                p_s_g,
                self._has_ties,
                self._extreme,
                self._intercept,
                self._slope[0],
                self._slope[1],
            )
            extreme_why = self.extreme_reason() if self._extreme else ""
            decoded = _decode_binary_reasons(codes, extreme_why)
            w_n = counts_arr[self._person]
            tot_n = float(w_n.sum())
            out_full = np.empty(len(BINARY_METRICS), dtype=np.float64)
            out_full[:8] = out_values
            if tot_n > 0.0:
                out_full[8] = _dot(self._logloss, w_n) / tot_n
            else:
                out_full[8] = np.nan
                decoded["log_loss"] = "There are no entries to evaluate."
            return out_full, decoded
        sums: NDArray[np.float64] | None = None
        if counts is None:
            w = np.ones(self.n)
            total = float(self.n)
            n_pos = float(self._y.sum())
            expected = float(self._risk.sum())
            diff = self._risk - self._y
            squared = _dot(diff, diff)
        else:
            w = np.asarray(counts, dtype=np.float64)[self._person]
            if self._linear is None:
                self._linear = self._linear_rows()
            sums = self._linear @ w
            total, n_pos, expected, squared = (float(s) for s in sums[:4])
        if total <= 0:
            for name in BINARY_METRICS:
                reasons[name] = "There are no entries to evaluate."
            return values, reasons
        n_neg = total - n_pos

        pos = w * self._y
        neg = w - pos
        if self._has_ties:
            pos_g = np.add.reduceat(pos, self._starts)
            neg_g = np.add.reduceat(neg, self._starts)
        else:
            pos_g, neg_g = pos, neg
        n_g = pos_g + neg_g
        occupied = int(np.count_nonzero(n_g > 0))

        one_class: str | None = None
        if n_pos <= 0:
            one_class = "There are no entries with the outcome."
        elif n_neg <= 0:
            one_class = "Every entry has the outcome."
        constant = occupied < 2

        # AUROC: probability that a random positive outranks a random negative.
        if one_class is not None:
            reasons["auroc"] = one_class
        elif constant:
            reasons["auroc"] = "Every entry has the same risk, so entries cannot be ranked."
        else:
            below = np.cumsum(neg_g)
            below -= 0.5 * neg_g
            values[0] = _dot(pos_g, below) / (n_pos * n_neg)

        # Average precision over the distinct thresholds, highest risk first.
        if n_pos <= 0:
            reasons["auprc"] = "There are no entries with the outcome."
        else:
            pos_d = pos_g[::-1]
            tp = np.cumsum(pos_d)
            flagged = np.cumsum(neg_g[::-1])
            flagged += tp
            precision = np.divide(tp, flagged, out=np.zeros_like(tp), where=flagged > 0)
            values[1] = _dot(pos_d, precision) / n_pos

        observed = n_pos / total
        brier = squared / total
        values[2] = brier
        values[8] = _dot(self._logloss, w) / total
        reference = observed * (1.0 - observed)
        if reference > 0:
            values[3] = 1.0 - brier / reference
        else:
            reasons["brier_scaled"] = (
                f"{one_class} The Brier score of the mean risk is 0, so it cannot be scaled."
            )
        values[4] = observed - expected / total
        if expected > 0:
            values[7] = n_pos / expected
        else:
            reasons["observed_expected_ratio"] = "Every risk is 0, so no outcomes are expected."

        if one_class is not None:
            why = f"{one_class} A logistic recalibration has no finite solution."
            reasons["calibration_in_the_large"] = why
            reasons["calibration_slope"] = why
            return values, reasons
        if self._extreme:
            # Decided on every row, not the drawn ones: the point estimate has no value,
            # so the bootstrap samples are not used.
            why = self.extreme_reason()
            reasons["calibration_in_the_large"] = why
            reasons["calibration_slope"] = why
            return values, reasons
        store = counts is None
        if store:
            # The point estimate starts from log(O/E), close to the answer when risks are
            # small, and from there the slope fit starts at the fitted intercept and 1.
            start = math.log(n_pos / expected) if expected > 0 else 0.0
            intercept = self._fit_intercept(n_g, pos_g, start, None, store=True)
        else:
            assert sums is not None
            first = (float(sums[11]), float(sums[4]), float(sums[5]))
            intercept = self._fit_intercept(n_g, pos_g, self._intercept, first, store=False)
        if intercept.reason is None:
            values[5] = intercept.intercept
        else:
            reasons["calibration_in_the_large"] = intercept.reason
        if constant:
            reasons["calibration_slope"] = (
                "Every entry has the same risk, so the slope cannot be estimated."
            )
        else:
            if store:
                a0 = intercept.intercept if intercept.reason is None else 0.0
                slope = self._fit_slope(n_g, pos_g, neg_g, (a0, 1.0), None, store=True)
            else:
                assert sums is not None
                first_s = (float(sums[12]), *(float(v) for v in sums[6:11]))
                slope = self._fit_slope(n_g, pos_g, neg_g, self._slope, first_s, store=False)
            if slope.reason is None:
                values[6] = slope.slope
            else:
                reasons["calibration_slope"] = slope.reason
        if store:
            self._linear = None
            self._step0_cache = None
        return values, reasons

    def log_loss_person_totals(
        self, n_persons: int
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return per-person ``(logloss_sum, row_count)`` vectors for batched bootstraps."""
        ll_sum = np.bincount(self._person, weights=self._logloss, minlength=n_persons).astype(
            np.float64, copy=False
        )
        cnt = np.bincount(self._person, minlength=n_persons).astype(np.float64, copy=False)
        return ll_sum, cnt

    def analytical_intervals(
        self,
        point: NDArray[np.float64],
        confidence_level: float,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Compute person-clustered closed-form Wald intervals for binary metrics.

        Covers:
        - ``auroc``: exact person-clustered Obuchowski (1997) / Sun-Xu DeLong variance
          (algebraically identical to Sun-Xu DeLong when each person has one entry).
        - ``brier``, ``log_loss``, ``observed_minus_expected``, ``observed_expected_ratio``:
          person-clustered ratio-estimator variance.
        - ``calibration_in_the_large``, ``calibration_slope``: weighted-centered Huber-White
          person-clustered sandwich variance.

        ``auprc`` and ``brier_scaled`` have no closed-form analytical SE here and remain
        ``NaN``. Degenerate or unidentifiable cases (e.g. complete separation with zero
        variance, fewer than 2 clusters, or ill-conditioned Hessian) also remain ``NaN``.
        """
        n_metrics = len(BINARY_METRICS)
        lower = np.full(n_metrics, np.nan, dtype=np.float64)
        upper = np.full(n_metrics, np.nan, dtype=np.float64)
        n = self.n
        if n == 0:
            return lower, upper

        unique_persons, cluster = np.unique(self._person, return_inverse=True)
        cluster = cluster.reshape(-1).astype(np.intp)
        g_total = int(unique_persons.size)
        if g_total < 2:
            return lower, upper

        z = NormalDist().inv_cdf(0.5 + 0.5 * confidence_level)
        k_g = np.bincount(cluster, minlength=g_total).astype(np.float64)
        y = self._y

        # 1. AUROC: person-clustered Obuchowski-DeLong in O(N) on already-sorted risks
        if np.isfinite(point[0]):
            n_pos = float(y.sum())
            n_neg = float(n) - n_pos
            if n_pos >= 2.0 and n_neg >= 2.0:
                if self._has_ties:
                    pos_g = np.add.reduceat(y, self._starts)
                    neg_g = np.add.reduceat(1.0 - y, self._starts)
                    group_sizes = np.diff(np.append(self._starts, n))
                else:
                    pos_g = y
                    neg_g = 1.0 - y
                    group_sizes = None
                # Placement values V10 (for positives) and V01 (for negatives)
                neg_below = np.cumsum(neg_g) - 0.5 * neg_g
                v10_g = neg_below / n_neg
                pos_above = (n_pos - np.cumsum(pos_g)) + 0.5 * pos_g
                v01_g = pos_above / n_pos
                if group_sizes is not None:
                    v10 = np.repeat(v10_g, group_sizes)
                    v01 = np.repeat(v01_g, group_sizes)
                else:
                    v10 = v10_g
                    v01 = v01_g
                theta = float(point[0])
                s1_c = np.asarray(
                    np.bincount(cluster, weights=y * (v10 - theta), minlength=g_total),
                    dtype=np.float64,
                )
                s0_c = np.asarray(
                    np.bincount(cluster, weights=(1.0 - y) * (v01 - theta), minlength=g_total),
                    dtype=np.float64,
                )
                m1_c = np.bincount(cluster, weights=y, minlength=g_total)
                m0_c = np.bincount(cluster, weights=1.0 - y, minlength=g_total)
                g1 = int(np.count_nonzero(m1_c > 0))
                g0 = int(np.count_nonzero(m0_c > 0))
                if g1 >= 2 and g0 >= 2:
                    var_pos = (g1 / (g1 - 1.0)) * _dot(s1_c, s1_c) / (n_pos * n_pos)
                    var_neg = (g0 / (g0 - 1.0)) * _dot(s0_c, s0_c) / (n_neg * n_neg)
                    cov_pn = (g_total / (g_total - 1.0)) * _dot(s1_c, s0_c) / (n_pos * n_neg)
                    var_auc = var_pos + var_neg + 2.0 * cov_pn
                    if var_auc <= 0.0 and (var_pos > 0.0 or var_neg > 0.0):
                        # PSD fallback if finite-sample scaling overshoots on tiny mixed clusters
                        psi = s1_c / n_pos + s0_c / n_neg
                        var_auc = (g_total / (g_total - 1.0)) * _dot(psi, psi)
                    if np.isfinite(var_auc) and var_auc > 0.0:
                        se = math.sqrt(var_auc)
                        lower[0] = max(0.0, theta - z * se)
                        upper[0] = min(1.0, theta + z * se)

        # Helper for person-clustered ratio-estimator variance of an entry mean
        def _mean_se(entry_vals: NDArray[np.float64], mean_val: float) -> float | None:
            s_g = np.asarray(
                np.bincount(cluster, weights=entry_vals, minlength=g_total), dtype=np.float64
            )
            diff = s_g - mean_val * k_g
            var = (g_total / (g_total - 1.0)) * _dot(diff, diff) / (float(n) * float(n))
            if not np.isfinite(var) or var < 0.0:
                return None
            return math.sqrt(var)

        # 2. Brier score (index 2)
        if np.isfinite(point[2]):
            se = _mean_se((self._risk - y) ** 2, float(point[2]))
            if se is not None:
                lower[2] = max(0.0, float(point[2]) - z * se)
                upper[2] = min(1.0, float(point[2]) + z * se)

        # 3. Calibration-in-the-large (index 4)
        if np.isfinite(point[4]):
            se = _mean_se(y - self._risk, float(point[4]))
            if se is not None:
                lower[4] = max(-1.0, float(point[4]) - z * se)
                upper[4] = min(1.0, float(point[4]) + z * se)

        # 4. Log-loss (index 8)
        if np.isfinite(point[8]):
            se = _mean_se(self._logloss, float(point[8]))
            if se is not None:
                lower[8] = max(0.0, float(point[8]) - z * se)
                upper[8] = float(point[8]) + z * se

        # 5. Observed / expected ratio (index 7)
        if np.isfinite(point[7]):
            denom = float(self._risk.sum())
            if denom > 0.0:
                y_g = np.asarray(
                    np.bincount(cluster, weights=y, minlength=g_total), dtype=np.float64
                )
                r_g = np.asarray(
                    np.bincount(cluster, weights=self._risk, minlength=g_total), dtype=np.float64
                )
                rho = float(point[7])
                diff = y_g - rho * r_g
                var_oe = (g_total / (g_total - 1.0)) * _dot(diff, diff) / (denom * denom)
                if np.isfinite(var_oe) and var_oe >= 0.0:
                    se = math.sqrt(var_oe)
                    lower[7] = max(0.0, rho - z * se)
                    upper[7] = rho + z * se

        # 6. Calibration intercept (index 5): 1D clustered Huber-White sandwich
        if np.isfinite(point[5]):
            p_i = _expit(self._intercept + self._x)
            h_int = float(_dot(p_i, 1.0 - p_i))
            if h_int > 1e-12:
                u_g = np.asarray(
                    np.bincount(cluster, weights=y - p_i, minlength=g_total), dtype=np.float64
                )
                var_int = (g_total / (g_total - 1.0)) * _dot(u_g, u_g) / (h_int * h_int)
                if np.isfinite(var_int) and var_int >= 0.0:
                    se = math.sqrt(var_int)
                    lower[5] = float(point[5]) - z * se
                    upper[5] = float(point[5]) + z * se

        # 7. Calibration slope (index 6): weighted-centered clustered Huber-White sandwich
        if np.isfinite(point[6]) and g_total >= 3:
            a_s, b_s = self._slope
            p_s = _expit(a_s + b_s * self._x)
            v_s = p_s * (1.0 - p_s)
            w_sum = float(v_s.sum())
            if w_sum > 1e-12:
                x_bar = _dot(v_s, self._x) / w_sum
                x_c = self._x - x_bar
                s_xx = float(_dot(v_s * x_c, x_c))
                if s_xx > 1e-12 * max(w_sum, 1.0):
                    u1_g = np.asarray(
                        np.bincount(cluster, weights=(y - p_s) * x_c, minlength=g_total),
                        dtype=np.float64,
                    )
                    var_sl = (g_total / (g_total - 1.0)) * _dot(u1_g, u1_g) / (s_xx * s_xx)
                    if np.isfinite(var_sl) and var_sl >= 0.0:
                        se = math.sqrt(var_sl)
                        lower[6] = float(point[6]) - z * se
                        upper[6] = float(point[6]) + z * se

        return lower, upper

    @property
    def extreme(self) -> int:
        """The number of rows whose risk is within ``1e-12`` of 0 or 1 (or beyond)."""
        return self._extreme

    def extreme_reason(self) -> str:
        """Say why the logistic calibration fits are not made when risks are 0 or 1.

        The reason is printed and exported, so it does not give the number of such
        entries: under a minimum cell count above 5 that number could be a small count.
        """
        many = "Every entry has" if self._extreme == self.n else "Some entries have"
        return (
            f"{many} a risk of exactly 0 or 1 (within 1e-12), which has no logit; a "
            "logistic calibration fit would depend on where such risks are clipped rather "
            "than on the data."
        )

    def recalibration(
        self,
        counts: NDArray[np.float64] | None = None,
        *,
        method: Literal["intercept", "slope"],
        start: tuple[float, float] | None = None,
    ) -> tuple[float, float, str | None]:
        """Fit a logistic recalibration of the risks and return its coefficients.

        The same fits as the calibration intercept and slope of `metrics`:
        ``"intercept"`` fits ``logit(P(outcome)) = a + logit(risk)``, ``"slope"`` fits
        ``a + b * logit(risk)``. ``recalibrate`` uses them as the adjustment of a model's
        risks. ``"slope"`` is not fitted when every drawn entry has the same risk, or
        when any entry has a risk within ``1e-12`` of 0 or 1 (see `adjusted_risk`);
        ``"intercept"`` is fitted then.

        Args:
            counts: How many times each person counts, as in `metrics`; a count
                of 0 leaves a person out, which is how a fold's adjustment is fitted
                without the fold. ``None`` counts everyone once.
            method: ``"intercept"`` (slope fixed at 1) or ``"slope"``.
            start: A previous fit to start from, in a bootstrap sample. The fit then
                stops once a Newton step is small, as a bootstrap call of
                `metrics` does. Without it the fit starts as the point estimate
                of `metrics` does (the intercept at log(O/E), then the slope fit
                at the fitted intercept and 1) and converges tightly.

        Returns:
            The intercept, the slope (1 for ``"intercept"``) and ``None``; or NaN, NaN
            and the reason the fit failed. Nothing is stored, so calls may run in
            parallel threads.
        """
        w = (
            np.ones(self.n)
            if counts is None
            else np.asarray(counts, dtype=np.float64)[self._person]
        )
        pos = w * self._y
        neg = w - pos
        if self._has_ties:
            pos_g = np.add.reduceat(pos, self._starts)
            neg_g = np.add.reduceat(neg, self._starts)
        else:
            pos_g, neg_g = pos, neg
        n_g = pos_g + neg_g
        total = float(n_g.sum())
        n_pos = float(pos_g.sum())
        if n_pos <= 0 or n_pos >= total:
            return (
                math.nan,
                math.nan,
                "A recalibration needs entries with and without the outcome.",
            )
        if method == "slope":
            drawn = self._risk_g[n_g > 0]
            if drawn.size == 0 or drawn[0] == drawn[-1]:
                return (
                    math.nan,
                    math.nan,
                    "Every entry has the same risk, so the slope cannot be estimated.",
                )
            if self._extreme:
                return math.nan, math.nan, self.extreme_reason()
        precise = start is None
        if method == "intercept" or start is None:
            if start is not None:
                a0 = start[0]
            else:
                expected = _dot(n_g, self._risk_g)
                a0 = math.log(n_pos / expected) if expected > 0 else 0.0
            fit = self._fit_intercept(n_g, pos_g, a0, None, store=False, precise=precise)
            if method == "intercept" or fit.reason is not None:
                return fit.intercept, 1.0 if fit.reason is None else math.nan, fit.reason
            start = (fit.intercept, 1.0)
        fit = self._fit_slope(n_g, pos_g, neg_g, start, None, store=False, precise=precise)
        return fit.intercept, fit.slope, fit.reason

    def _intercept_state(
        self, n_g: NDArray[np.float64], pos_g: NDArray[np.float64], a: float
    ) -> tuple[float, float, float]:
        """Log-likelihood, gradient and Hessian (negated) of the intercept fit at ``a``."""
        eta = a + self._x_g
        log1pexp = np.logaddexp(0.0, eta)
        p = np.exp(eta - log1pexp)
        return (
            _dot(pos_g, eta) - _dot(n_g, log1pexp),
            float(pos_g.sum()) - _dot(n_g, p),
            _dot(n_g, p * (1.0 - p)),
        )

    def _fit_intercept(
        self,
        n_g: NDArray[np.float64],
        pos_g: NDArray[np.float64],
        start: float,
        first: tuple[float, float, float] | None,
        *,
        store: bool,
        precise: bool | None = None,
    ) -> _Fit:
        """Logistic regression of the outcome on an intercept, logit(risk) as offset.

        Newton's method with step halving: a step that lowers the log-likelihood is
        halved until it does not, so a start far from the answer (a model that predicts
        an eighth of the risk) cannot overshoot. A bootstrap fit starts from the point
        estimate with ``first`` (log-likelihood, gradient, Hessian) from the linear
        sums; it converges quadratically, so once a step is below ``_ACCEPT_STEP`` the
        error left is of the order of its square and it stops. ``precise`` chooses the
        tolerance on its own; by default the point estimate (``store``) is precise.
        """
        a = start
        ll, gradient, hessian = self._intercept_state(n_g, pos_g, a) if first is None else first
        tolerance = _TOLERANCE if (store if precise is None else precise) else _ACCEPT_STEP
        for _ in range(_MAX_ITERATIONS):
            if not hessian > 0:
                break
            step = gradient / hessian
            if abs(step) < tolerance * (1.0 + abs(a)):
                a += step
                if store:
                    self._intercept = a
                return _Fit(a, 1.0, None)
            for _ in range(_MAX_HALVINGS):
                state = self._intercept_state(n_g, pos_g, a + step)
                if state[0] >= ll - 1e-12 * abs(ll):
                    break
                step /= 2.0
            else:
                break
            a += step
            ll, gradient, hessian = state
            if not abs(a) < _MAX_COEFFICIENT:
                break
        return _Fit(np.nan, 1.0, "The logistic recalibration did not converge.")

    def _slope_state(
        self, n_g: NDArray[np.float64], pos_g: NDArray[np.float64], a: float, b: float
    ) -> tuple[float, float, float, float, float, float]:
        """Log-likelihood, gradient and Hessian (negated) of the slope fit at ``(a, b)``."""
        x = self._x_g
        eta = a + b * x
        log1pexp = np.logaddexp(0.0, eta)
        p = np.exp(eta - log1pexp)
        r = pos_g - n_g * p
        v = n_g * p * (1.0 - p)
        return (
            _dot(pos_g, eta) - _dot(n_g, log1pexp),
            float(r.sum()),
            _dot(r, x),
            float(v.sum()),
            _dot(v, x),
            _dot(v, self._x2_g),
        )

    def _separated_grouped(self, pos_g: NDArray[np.float64], neg_g: NDArray[np.float64]) -> bool:
        """Whether one risk threshold splits the grouped entries by outcome (with ties)."""
        x_pos, x_neg = self._x_g[pos_g > 0], self._x_g[neg_g > 0]
        return bool(np.max(x_neg) <= np.min(x_pos) or np.max(x_pos) <= np.min(x_neg))

    def _separated(self, w: NDArray[np.float64]) -> bool:
        """Whether one risk threshold splits the drawn entries by outcome (with ties)."""
        pos = w * self._y
        neg = w - pos
        if self._has_ties:
            return self._separated_grouped(
                np.add.reduceat(pos, self._starts),
                np.add.reduceat(neg, self._starts),
            )
        return self._separated_grouped(pos, neg)

    def _fit_slope(
        self,
        n_g: NDArray[np.float64],
        pos_g: NDArray[np.float64],
        neg_g: NDArray[np.float64],
        start: tuple[float, float],
        first: tuple[float, ...] | None,
        *,
        store: bool,
        precise: bool | None = None,
    ) -> _Fit:
        """Logistic regression of the outcome on an intercept and logit(risk).

        Newton's method with step halving on the log-likelihood, as for the intercept.
        Without separation the log-likelihood is strictly concave with a finite maximum,
        so the fit converges; with separation it has none.
        """
        if self._separated_grouped(pos_g, neg_g):
            return _Fit(
                np.nan,
                np.nan,
                "The logistic recalibration did not converge: one risk threshold "
                "separates the entries with the outcome from those without it, so the "
                "slope has no finite value.",
            )
        a, b = start
        state = self._slope_state(n_g, pos_g, a, b) if first is None else first
        ll, g0, g1, h00, h01, h11 = state
        tolerance = _TOLERANCE if (store if precise is None else precise) else _ACCEPT_STEP
        for _ in range(_MAX_ITERATIONS):
            det = h00 * h11 - h01 * h01
            if not det > 1e-300:
                break
            da = (h11 * g0 - h01 * g1) / det
            db = (h00 * g1 - h01 * g0) / det
            if abs(da) + abs(db) < tolerance * (1.0 + abs(a) + abs(b)):
                a += da
                b += db
                if store:
                    self._slope = (a, b)
                return _Fit(a, b, None)
            for _ in range(_MAX_HALVINGS):
                state = self._slope_state(n_g, pos_g, a + da, b + db)
                if state[0] >= ll - 1e-12 * abs(ll):
                    break
                da /= 2.0
                db /= 2.0
            else:
                break
            a += da
            b += db
            ll, g0, g1, h00, h01, h11 = state
            if not (abs(a) < _MAX_COEFFICIENT and abs(b) < _MAX_COEFFICIENT):
                break
        if self._separated_grouped(pos_g, neg_g):
            return _Fit(
                np.nan,
                np.nan,
                "The logistic recalibration did not converge: one risk threshold "
                "separates the entries with the outcome from those without it, so the "
                "slope has no finite value.",
            )
        return _Fit(np.nan, np.nan, "The logistic recalibration did not converge.")


class SmoothedCalibration:
    """A loess calibration curve, the ICI, E50 and E90, for repeated weighted calls.

    The smoother is local quadratic regression of the outcome on the risk with tricube
    weights over the nearest 75% of entries, as R's ``loess(outcome ~ risk)`` with its
    defaults. Entries with the same risk are pooled, which gives the same fit. With
    more than ``_MAX_POINTS`` distinct risks the entries are pooled into
    ``_BINS`` bins of consecutive risks instead, which changes the fit by far less than
    its sampling error and keeps each bootstrap sample cheap.

    The curve is given only at grid points that some entry's risk lies within half a grid
    step of; `support` counts those entries at each grid point. An export or report
    shows the curve only where that support is at least its minimum cell count. Even
    there the curve is not a count: a point supported by exactly that many entries still
    reflects their outcomes through the smoother.

    Args:
        risk: Predicted risks between 0 and 1, shape ``(n,)``.
        outcome: Observed outcomes, shape ``(n,)``.
        person_index: For each row, its person's position in the per-person counts
            passed to `estimate`. Defaults to one person per row.
    """

    __slots__ = (
        "_order",
        "_person",
        "_risk",
        "_starts",
        "_support_high",
        "_support_low",
        "_y",
    )

    def __init__(
        self,
        risk: NDArray[np.float64],
        outcome: NDArray[np.bool_],
        person_index: NDArray[np.int32 | np.intp] | None = None,
    ) -> None:
        risk = np.asarray(risk, dtype=np.float64)
        order = _argsort_f64_stable(risk)
        sorted_risk = risk[order]
        sorted_y = np.asarray(outcome, dtype=np.float64)[order]
        sorted_person: NDArray[np.int32 | np.intp] = (
            order if person_index is None else np.asarray(person_index, dtype=np.intp)[order]
        )
        self._init_sorted(sorted_risk, sorted_y, sorted_person, order=order, starts=None)

    @classmethod
    def _from_sorted(
        cls,
        sorted_risk: NDArray[np.float64],
        sorted_y: NDArray[np.float64],
        sorted_person: NDArray[np.int32 | np.intp],
        *,
        order: NDArray[np.int32 | np.intp] | None = None,
        starts: NDArray[np.int32 | np.intp] | None = None,
    ) -> SmoothedCalibration:
        self = object.__new__(cls)
        self._init_sorted(sorted_risk, sorted_y, sorted_person, order=order, starts=starts)
        return self

    def _init_sorted(
        self,
        sorted_risk: NDArray[np.float64],
        sorted_y: NDArray[np.float64],
        sorted_person: NDArray[np.int32 | np.intp],
        *,
        order: NDArray[np.int32 | np.intp] | None,
        starts: NDArray[np.int32 | np.intp] | None,
    ) -> None:
        self._order: NDArray[np.int32 | np.intp] | None = order
        self._risk = sorted_risk
        self._y = sorted_y
        self._person = sorted_person
        if starts is None:
            if sorted_risk.size:
                new_group = np.empty(sorted_risk.size, dtype=bool)
                new_group[0] = True
                np.not_equal(sorted_risk[1:], sorted_risk[:-1], out=new_group[1:])
                starts_arr: NDArray[np.int32 | np.intp] = np.flatnonzero(new_group)
            else:
                starts_arr = np.zeros(0, dtype=np.intp)
        else:
            starts_arr = starts
        if starts_arr.size > _MAX_POINTS:
            # Bins start at the first tie group at or after each equal-count position,
            # so that entries with the same risk stay in one bin.
            targets = np.linspace(0, sorted_risk.size, _BINS, endpoint=False)
            chosen = np.searchsorted(starts_arr, targets, side="left")
            starts_arr = starts_arr[np.unique(np.clip(chosen, 0, starts_arr.size - 1))]
        self._starts = starts_arr
        half = float(CURVE_GRID[1] - CURVE_GRID[0]) / 2 + 1e-12
        self._support_low = np.searchsorted(self._risk, CURVE_GRID - half, side="left")
        self._support_high = np.searchsorted(self._risk, CURVE_GRID + half, side="right")

    def _support(self, w: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the weighted number of entries within half a grid step of each grid point."""
        cumulative = np.empty(w.size + 1, dtype=np.float64)
        cumulative[0] = 0.0
        np.cumsum(w, out=cumulative[1:])
        return np.asarray(
            cumulative[self._support_high] - cumulative[self._support_low], dtype=np.float64
        )

    def support(self) -> NDArray[np.int64]:
        """Return the curve's support: the number of entries near each grid point.

        At each point of `CURVE_GRID`, the number of entries whose risk lies within
        half a grid step (0.005) of it. The curve is given where the support is at least
        1. An entry whose risk lies exactly between two grid points counts for both.
        """
        return np.rint(self._support(np.ones(self._risk.size))).astype(np.int64)

    def _native_spec(self) -> tuple[Any, ...]:
        """Return smoother arrays for batched native bootstrap."""
        return (
            self._person,
            self._risk,
            self._y,
            self._starts,
            self._support_low,
            self._support_high,
        )

    def estimate(
        self,
        counts: NDArray[np.float64] | None = None,
        weights: NDArray[np.float64] | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], str | None]:
        """Return the ICI, E50 and E90, the curve on `CURVE_GRID`, and a reason.

        Args:
            counts: How many times each person was drawn, or ``None`` for the data as
                they are.
            weights: A weight for each row, in the order the rows were given, multiplied
                with the counts: the censoring weights of a survival evaluation, 0 for an
                entry whose status at the horizon is not known. ``None`` weighs every
                row 1.

        Returns:
            The three metrics in the order of `SMOOTHED_METRICS` (NaN if the curve
            cannot be fitted), the smoothed observed risk at each grid point, between 0
            and 1 (NaN where no predicted risk lies within half a grid step), and why
            the metrics are missing, if they are.
        """
        metrics = np.full(len(SMOOTHED_METRICS), np.nan)
        curve = np.full(CURVE_GRID.size, np.nan)
        if self._risk.size == 0:
            return metrics, curve, "There are no entries to evaluate."
        if (native := native_module()) is not None:
            counts_arr = None if counts is None else np.ascontiguousarray(counts, dtype=np.float64)
            weights_arr = (
                None if weights is None else np.ascontiguousarray(weights, dtype=np.float64)
            )
            order_arr = None if weights is None else self._order
            if weights is None or order_arr is not None:
                out_m, out_c, status = native.smoothed_calibration_weighted(
                    counts_arr,
                    weights_arr,
                    self._person,
                    order_arr,
                    self._risk,
                    self._y,
                    self._starts,
                    self._support_low,
                    self._support_high,
                    CURVE_GRID,
                )
                return out_m, out_c, _SMOOTHED_REASONS.get(int(status))
        w = np.ones(self._risk.size) if counts is None else counts[self._person]
        if weights is not None:
            assert self._order is not None
            w = w * np.asarray(weights, dtype=np.float64)[self._order]
        n = np.add.reduceat(w, self._starts)
        sum_y = np.add.reduceat(w * self._y, self._starts)
        sum_x = np.add.reduceat(w * self._risk, self._starts)
        keep = n > 0
        n, sum_x, sum_y = n[keep], sum_x[keep], sum_y[keep]
        x = sum_x / n
        if x.size < 3:
            return metrics, curve, "A smoothed curve needs at least three distinct risks."
        y_mean = sum_y / n
        # The curve is given only where predicted risks were seen: at grid points within
        # half a grid step of one (support of at least one entry, as drawn). Between
        # clusters of risks a local quadratic fit swings far outside 0 to 1 (seen on a
        # model with eight distinct risks), and such values describe nobody. A smoothed
        # share is kept between 0 and 1.
        inside = self._support(w) > 0
        if inside.any():
            both = _loess(x, y_mean, n, np.concatenate([x, CURVE_GRID[inside]]))
            fitted = both[: x.size]
            if not np.isfinite(fitted).all():
                return metrics, curve, "The smoothed calibration curve could not be fitted."
            curve[inside] = np.clip(both[x.size :], 0.0, 1.0)
        else:
            fitted = _loess(x, y_mean, n, x)
            if not np.isfinite(fitted).all():
                return metrics, curve, "The smoothed calibration curve could not be fitted."
        difference = np.abs(x - fitted)
        metrics[0] = _dot(n, difference) / float(n.sum())
        metrics[1:] = _quantile_with_counts(difference, n, (0.5, 0.9))
        return metrics, curve, None


def _solve_quadratic_moments(
    s0: NDArray[np.float64],
    s1: NDArray[np.float64],
    s2: NDArray[np.float64],
    s3: NDArray[np.float64],
    s4: NDArray[np.float64],
    b0: NDArray[np.float64],
    b1: NDArray[np.float64],
    b2: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Solve the 3x3 local-quadratic normal equations for the intercept term."""
    det = s0 * (s2 * s4 - s3 * s3) - s1 * (s1 * s4 - s2 * s3) + s2 * (s1 * s3 - s2 * s2)
    numerator = b0 * (s2 * s4 - s3 * s3) - s1 * (b1 * s4 - s3 * b2) + s2 * (b1 * s3 - s2 * b2)
    scale = s0 * s2 * s4
    fitted: NDArray[np.float64] = np.full(s0.size, np.nan)
    ok = np.abs(det) > 1e-10 * np.abs(scale)
    fitted[ok] = numerator[ok] / det[ok]
    return fitted


def _loess_local(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    n: NDArray[np.float64],
    at: NDArray[np.float64],
    rad: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Local-coordinate quadratic loess solve (zero cancellation for narrow neighbourhoods)."""
    d = x[None, :] - at[:, None]
    d /= rad[:, None]
    cube = np.abs(d)
    np.minimum(cube, 1.0, out=cube)
    cube *= cube * cube
    np.subtract(1.0, cube, out=cube)
    np.maximum(cube, 0.0, out=cube)
    t = cube * cube
    t *= cube
    t *= n[None, :]
    td = t * d
    td2 = td * d
    s0, s1, s2 = t.sum(axis=1), td.sum(axis=1), td2.sum(axis=1)
    td3 = td2 * d
    s3 = td3.sum(axis=1)
    td3 *= d
    s4 = td3.sum(axis=1)
    b0, b1, b2 = t @ y, td @ y, td2 @ y
    return _solve_quadratic_moments(s0, s1, s2, s3, s4, b0, b1, b2)


def _loess_dgemm(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    n: NDArray[np.float64],
    at: NDArray[np.float64],
    rad: NDArray[np.float64],
    span_x: float,
) -> NDArray[np.float64]:
    """Single-DGEMM loess solve via centered coordinates and binomial moment shift."""
    mu = 0.5 * (float(x[0]) + float(x[-1]))
    half_span = 0.5 * span_x
    u = (x - mu) / half_span
    a = (at - mu) / half_span
    u2 = u * u
    u3 = u2 * u
    u4 = u2 * u2
    basis = np.column_stack([np.ones_like(u), u, u2, u3, u4, y, u * y, u2 * y])
    d = np.abs(x[None, :] - at[:, None])
    d /= rad[:, None]
    np.minimum(d, 1.0, out=d)
    d *= d * d
    np.subtract(1.0, d, out=d)
    t = d * d
    t *= d
    t *= n[None, :]
    moments = t @ basis
    m0, m1, m2, m3, m4 = moments[:, 0], moments[:, 1], moments[:, 2], moments[:, 3], moments[:, 4]
    g0, g1, g2 = moments[:, 5], moments[:, 6], moments[:, 7]
    a2 = a * a
    a3 = a2 * a
    a4 = a2 * a2
    s0 = m0
    s1 = m1 - a * m0
    s2 = m2 - 2.0 * a * m1 + a2 * m0
    s3 = m3 - 3.0 * a * m2 + 3.0 * a2 * m1 - a3 * m0
    s4 = m4 - 4.0 * a * m3 + 6.0 * a2 * m2 - 4.0 * a3 * m1 + a4 * m0
    b0 = g0
    b1 = g1 - a * g0
    b2 = g2 - 2.0 * a * g1 + a2 * g0
    det = s0 * (s2 * s4 - s3 * s3) - s1 * (s1 * s4 - s2 * s3) + s2 * (s1 * s3 - s2 * s2)
    scale = s0 * s2 * s4
    # Binomial moment shifting loses digits when shifted moments collapse relative to
    # global O(s0) terms (e.g. degenerate 1-2 point windows or tight clusters inside a
    # wide gap). Fall back to exact local coordinates on any such point.
    conditioned = (
        (s0 > 0.0)
        & (np.abs(a) <= 2.0)
        & (s2 >= 1e-3 * s0)
        & (s4 >= 1e-5 * s0)
        & (np.abs(det) > 1e-10 * np.abs(scale))
        & (np.abs(det) >= 1e-8 * s0 * s0 * s0)
    )
    fitted: NDArray[np.float64] = np.empty(s0.size, dtype=np.float64)
    if bool(conditioned.any()):
        s1c, s2c, s3c, s4c = (
            s1[conditioned],
            s2[conditioned],
            s3[conditioned],
            s4[conditioned],
        )
        b0c, b1c, b2c = b0[conditioned], b1[conditioned], b2[conditioned]
        numerator = (
            b0c * (s2c * s4c - s3c * s3c)
            - s1c * (b1c * s4c - s3c * b2c)
            + s2c * (b1c * s3c - s2c * b2c)
        )
        fitted[conditioned] = numerator / det[conditioned]
    fallback = ~conditioned
    if bool(fallback.any()):
        fitted[fallback] = _loess_local(x, y, n, at[fallback], rad[fallback])
    return fitted


def _loess(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    n: NDArray[np.float64],
    at: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Local quadratic fit of ``y`` on sorted ``x``, with ``n`` entries per point.

    The neighbourhood of each evaluation point holds the nearest ``span * sum(n)``
    entries; its minimal radius is computed directly from the sorted minimal-weight
    intervals via a single binary search.
    """
    if at.size == 0:
        return np.empty(0, dtype=np.float64)
    m = x.size
    total_n = float(n.sum())
    q = math.floor(_LOESS_SPAN * total_n + 1e-12 * max(1.0, total_n))
    if q <= 0:
        rad = np.full(at.size, 1e-300, dtype=np.float64)
    else:
        cumulative = np.empty(m + 1, dtype=np.float64)
        cumulative[0] = 0.0
        np.cumsum(n, out=cumulative[1:])
        right = cumulative.searchsorted(cumulative[:m] + q, side="left")
        valid = right <= m
        if not valid.any():
            x_left = x[:1]
            x_right = x[-1:]
        else:
            x_left = x[valid]
            x_right = x[right[valid] - 1]
        mids = x_left + x_right
        idx = mids.searchsorted(2.0 * at, side="left")
        last = x_left.size - 1
        j_hi = np.minimum(idx, last)
        j_lo = np.maximum(idx - 1, 0)
        rad_hi = np.maximum(at - x_left[j_hi], x_right[j_hi] - at)
        rad_lo = np.maximum(at - x_left[j_lo], x_right[j_lo] - at)
        rad = np.maximum(np.minimum(rad_lo, rad_hi), 1e-300)

    span_x = float(x[-1] - x[0])
    # Use global DGEMM + binomial shift only where rad / span_x >= 0.25 so shifting
    # fourth moments cannot lose precision on narrow rare-outcome neighbourhoods.
    use_dgemm = (span_x > 0.0) & (rad >= 0.25 * span_x)
    if bool(use_dgemm.all()):
        return _loess_dgemm(x, y, n, at, rad, span_x)
    if not bool(use_dgemm.any()):
        return _loess_local(x, y, n, at, rad)
    fitted = np.empty(at.size, dtype=np.float64)
    fitted[use_dgemm] = _loess_dgemm(x, y, n, at[use_dgemm], rad[use_dgemm], span_x)
    local = ~use_dgemm
    fitted[local] = _loess_local(x, y, n, at[local], rad[local])
    return fitted


def _quantile_with_counts(
    values: NDArray[np.float64], n: NDArray[np.float64], probabilities: tuple[float, ...]
) -> NDArray[np.float64]:
    """Quantiles of values repeated ``n`` times, as R's default (type 7) would give."""
    order = np.argsort(values, kind="stable")
    v, cumulative = values[order], np.cumsum(n[order])
    total = float(cumulative[-1])
    result = np.empty(len(probabilities))
    for i, p in enumerate(probabilities):
        position = (total - 1.0) * p
        below, above = math.floor(position), math.ceil(position)
        v_below = v[np.searchsorted(cumulative, below, side="right")]
        v_above = v[np.searchsorted(cumulative, above, side="right")]
        result[i] = v_below + (position - below) * (v_above - v_below)
    return result


def bootstrap_counts(n_persons: int, rng: np.random.Generator) -> NDArray[np.float64]:
    """Draw one bootstrap sample of people.

    Args:
        n_persons: The number of distinct people.
        rng: The random generator.

    Returns:
        How many times each person was drawn, shape ``(n_persons,)``. Every row of a
        person gets that person's count, so rows of one person travel together.
    """
    drawn = np.bincount(rng.integers(0, n_persons, n_persons), minlength=n_persons)
    counts: NDArray[np.float64] = drawn.astype(np.float64)
    return counts


def percentile_interval(
    samples: NDArray[np.float64], confidence_level: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return percentile bootstrap limits per column, ignoring undefined samples.

    Args:
        samples: Bootstrap estimates, shape ``(n_samples, n_metrics)``; NaN where a
            sample left the metric undefined.
        confidence_level: Coverage of the interval.

    Returns:
        Lower and upper limits, shape ``(n_metrics,)``; NaN for a column with no
        defined sample.
    """
    alpha = (1.0 - confidence_level) / 2.0
    lower = np.full(samples.shape[1], np.nan)
    upper = np.full(samples.shape[1], np.nan)
    for j in range(samples.shape[1]):
        column = samples[:, j]
        column = column[np.isfinite(column)]
        if column.size:
            lower[j], upper[j] = np.quantile(column, [alpha, 1.0 - alpha])
    return lower, upper


def wilson_interval(
    successes: NDArray[np.float64], n: NDArray[np.float64], confidence_level: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return Wilson score limits for proportions.

    Args:
        successes: Number of events per group.
        n: Group sizes, all positive.
        confidence_level: Coverage of the interval.

    Returns:
        Lower and upper limits per group.
    """
    z = NormalDist().inv_cdf(0.5 + confidence_level / 2.0)
    p = successes / n
    denominator = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denominator
    half = z * np.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denominator
    p_clamped = np.clip(p, 0.0, 1.0)
    lower = np.where(successes <= 0.0, 0.0, np.clip(centre - half, 0.0, p_clamped))
    upper = np.where(successes >= n, 1.0, np.clip(centre + half, p_clamped, 1.0))
    return lower, upper


def calibration_by_risk_group(
    risk: NDArray[np.float64],
    outcome: NDArray[np.bool_],
    confidence_level: float,
    *,
    _sorted: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None,
) -> dict[str, NDArray[np.float64] | NDArray[np.int64]]:
    """Return observed against predicted risk in up to ten groups of predicted risk.

    The groups are cut at the 10th to 90th percentiles of the risk. Entries with the
    same risk always fall in the same group, so with ties two or more cuts coincide and
    their groups merge; there are then fewer than ten groups, and they are not deciles.
    The groups that remain are numbered from 1 without gaps.

    Args:
        risk: Predicted risks.
        outcome: Observed outcomes.
        confidence_level: Coverage of the Wilson interval of the observed risk.

    Returns:
        Columns ``risk_group``, ``min_risk``, ``max_risk``, ``n``, ``n_outcomes``,
        ``mean_risk``, ``observed_risk``, ``lower`` and ``upper`` as arrays, one entry
        per group.
    """
    if risk.size == 0:
        empty_i = np.zeros(0, dtype=np.int64)
        empty_f = np.zeros(0, dtype=np.float64)
        return {
            "risk_group": empty_i,
            "min_risk": empty_f,
            "max_risk": empty_f,
            "n": empty_i,
            "n_outcomes": empty_i,
            "mean_risk": empty_f,
            "observed_risk": empty_f,
            "lower": empty_f,
            "upper": empty_f,
        }
    if _sorted is not None:
        s_risk, s_y = _sorted
        cuts = _decile_cuts_from_sorted(s_risk)
        edges = np.empty(11, dtype=np.intp)
        edges[0] = 0
        edges[1:10] = np.searchsorted(s_risk, cuts, side="right")
        edges[10] = s_risk.size
        counts = np.diff(edges)
        keep_idx = np.flatnonzero(counts > 0)
        n_k_i = counts[keep_idx].astype(np.int64)
        n_k = n_k_i.astype(np.float64)
        m = keep_idx.size
        low = np.empty(m, dtype=np.float64)
        high = np.empty(m, dtype=np.float64)
        events = np.empty(m, dtype=np.float64)
        risk_sum = np.empty(m, dtype=np.float64)
        for j, g in enumerate(keep_idx):
            g_i = int(g)
            lo_i, hi_i = int(edges[g_i]), int(edges[g_i + 1])
            low[j] = s_risk[lo_i]
            high[j] = s_risk[hi_i - 1]
            events[j] = float(s_y[lo_i:hi_i].sum())
            risk_sum[j] = float(s_risk[lo_i:hi_i].sum())
        lower, upper = wilson_interval(events, n_k, confidence_level)
        return {
            "risk_group": np.arange(1, m + 1, dtype=np.int64),
            "min_risk": low,
            "max_risk": high,
            "n": n_k_i,
            "n_outcomes": np.rint(events).astype(np.int64),
            "mean_risk": risk_sum / n_k,
            "observed_risk": events / n_k,
            "lower": lower,
            "upper": upper,
        }
    cuts = np.quantile(risk, np.arange(1, 10) / 10)
    bucket = np.searchsorted(cuts, risk, side="left")
    n = np.bincount(bucket, minlength=10)
    events = np.asarray(
        np.bincount(bucket, weights=outcome.astype(np.float64), minlength=10), dtype=np.float64
    )
    risk_sum = np.asarray(np.bincount(bucket, weights=risk, minlength=10), dtype=np.float64)
    low = np.full(10, np.inf)
    high = np.full(10, -np.inf)
    np.minimum.at(low, bucket, risk)
    np.maximum.at(high, bucket, risk)
    keep = n > 0
    n_k = n[keep].astype(np.float64)
    lower, upper = wilson_interval(events[keep], n_k, confidence_level)
    return {
        "risk_group": np.arange(1, int(keep.sum()) + 1, dtype=np.int64),
        "min_risk": low[keep],
        "max_risk": high[keep],
        "n": n[keep].astype(np.int64),
        "n_outcomes": events[keep].astype(np.int64),
        "mean_risk": risk_sum[keep] / n_k,
        "observed_risk": events[keep] / n_k,
        "lower": lower,
        "upper": upper,
    }


def threshold_table(
    risk: NDArray[np.float64],
    outcome: NDArray[np.bool_],
    thresholds: NDArray[np.float64] | None = None,
    *,
    _sorted: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None,
) -> dict[str, NDArray[np.float64] | NDArray[np.int64]]:
    """Return the confusion counts and net benefit at each threshold of the grid.

    An entry is flagged when its risk is at least the threshold, as in R
    PatientLevelPrediction's threshold summary. Net benefit is
    ``TP / n - FP / n * t / (1 - t)``.

    Args:
        risk: Predicted risks.
        outcome: Observed outcomes.
        thresholds: The thresholds, below 1. Defaults to `THRESHOLD_GRID`; the
            parity tests pass R's own thresholds.

    Returns:
        Columns ``threshold``, ``true_positives``, ``false_positives``,
        ``true_negatives``, ``false_negatives``, ``sensitivity``, ``specificity``,
        ``positive_predictive_value``, ``negative_predictive_value`` and
        ``net_benefit``; NaN where a ratio has a zero denominator.
    """
    t = THRESHOLD_GRID if thresholds is None else np.asarray(thresholds, dtype=np.float64)
    n = int(risk.size)
    t_sorted = t.size <= 1 or bool(np.all(t[1:] >= t[:-1]))
    if _sorted is not None and t_sorted:
        s_risk, s_y = _sorted
        n_pos = int(np.rint(float(s_y.sum())))
        n_neg = n - n_pos
        if t.size == 0:
            tp = np.zeros(0, dtype=np.int64)
            fp = np.zeros(0, dtype=np.int64)
        else:
            idx = np.searchsorted(s_risk, t, side="left")
            m = t.size
            chunk_pos = np.empty(m, dtype=np.float64)
            for j in range(m - 1):
                chunk_pos[j] = float(s_y[idx[j] : idx[j + 1]].sum())
            chunk_pos[m - 1] = float(s_y[idx[m - 1] :].sum())
            tp = np.rint(np.cumsum(chunk_pos[::-1])[::-1]).astype(np.int64)
            fp = (n - idx.astype(np.int64)) - tp
    else:
        y = outcome.astype(bool)
        n_pos = int(np.count_nonzero(y))
        n_neg = n - n_pos
        if t.size == 0:
            tp = np.zeros(0, dtype=np.int64)
            fp = np.zeros(0, dtype=np.int64)
        elif t_sorted:
            pos_b = np.searchsorted(t, risk[y], side="right")
            neg_b = np.searchsorted(t, risk[~y], side="right")
            tp = np.cumsum(np.bincount(pos_b, minlength=t.size + 1)[:0:-1])[::-1].astype(np.int64)
            fp = np.cumsum(np.bincount(neg_b, minlength=t.size + 1)[:0:-1])[::-1].astype(np.int64)
        else:
            pos_risk = np.sort(risk[y])
            neg_risk = np.sort(risk[~y])
            tp = (n_pos - np.searchsorted(pos_risk, t, side="left")).astype(np.int64)
            fp = (n_neg - np.searchsorted(neg_risk, t, side="left")).astype(np.int64)
    fn = n_pos - tp
    tn = n_neg - fp

    def ratio(a: NDArray[np.int64], b: NDArray[np.int64]) -> NDArray[np.float64]:
        a_f, b_f = a.astype(np.float64), b.astype(np.float64)
        out: NDArray[np.float64] = np.full(t.size, np.nan)
        np.divide(a_f, b_f, out=out, where=b_f > 0)
        return out

    if n > 0:
        net_benefit = tp / n - fp / n * t / (1.0 - t)
    else:
        net_benefit = np.full(t.size, np.nan)
    return {
        "threshold": t.copy(),
        "true_positives": tp.astype(np.int64),
        "false_positives": fp.astype(np.int64),
        "true_negatives": tn.astype(np.int64),
        "false_negatives": fn.astype(np.int64),
        "sensitivity": ratio(tp, tp + fn),
        "specificity": ratio(tn, tn + fp),
        "positive_predictive_value": ratio(tp, tp + fp),
        "negative_predictive_value": ratio(tn, tn + fn),
        "net_benefit": net_benefit.astype(np.float64),
    }


# --- Survival ---------------------------------------------------------------------------
#
# Days at risk count from 1. An entry with the outcome on day d had it during day d; an
# entry censored on day d was followed to the end of day d. So on one day the outcomes
# come before the censoring, an entry censored on day d was at risk of the outcome on day
# d, and at horizon h (the end of day h at risk) an entry censored on day h is known to be
# without the outcome. At horizon h an entry is a *case* if it had the outcome on day h or
# earlier, a *control* if it is known to be without the outcome at the end of day h
# (followed to day h or longer without it), and of unknown status otherwise (censored
# before day h). Cases weigh 1 / G(day-), controls 1 / G(h-), where G(t-) is the reverse
# Kaplan-Meier probability of not being censored before day t: the left limit. Entries of
# unknown status weigh 0 and their weight is carried by the others with their follow-up:
# with this G the weights add up to the number of entries exactly, and the weighted cases
# to the number of entries times the Kaplan-Meier risk.


def _censoring_curves_from_events(
    day: NDArray[np.int64],
    event_day: NDArray[np.int64],
    event_weights: NDArray[np.float64],
    w: NDArray[np.float64],
    size: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    events = np.asarray(
        np.bincount(event_day, weights=event_weights, minlength=size), dtype=np.float64
    )
    total = np.asarray(np.bincount(day, weights=w, minlength=size), dtype=np.float64)
    at_risk = np.cumsum(total[::-1])[::-1]
    hazard = np.divide(events, at_risk, out=np.zeros(size), where=at_risk > 0)
    survival = np.cumprod(1.0 - hazard)
    free = at_risk - events
    censoring_hazard = np.divide(total - events, free, out=np.zeros(size), where=free > 0)
    censoring = np.ones(size)
    censoring[1:] = np.cumprod(1.0 - censoring_hazard)[:-1]
    return survival, censoring, at_risk


def censoring_curves(
    day: NDArray[np.int64], event: NDArray[np.bool_], w: NDArray[np.float64], size: int
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return the Kaplan-Meier curve, the censoring curve at the left limit, and those at risk.

    Args:
        day: Days at risk of each row, from 1 to ``size - 2``.
        event: Whether the row ended with the outcome.
        w: The weight of each row (how many times it was drawn).
        size: The length of the returned arrays.

    Returns:
        ``survival[d]``, the Kaplan-Meier probability of no outcome by the end of day
        ``d``; ``censoring[d]``, the reverse Kaplan-Meier probability of not being
        censored before day ``d`` (``censoring[1] == 1``); and ``at_risk[d]``, the
        weighted number of rows followed to day ``d`` or longer.
    """
    return _censoring_curves_from_events(day, day[event], w[event], w, size)


def kaplan_meier_risk(
    day: NDArray[np.int64], event: NDArray[np.bool_], horizon: int
) -> tuple[float, float, int]:
    """Return the Kaplan-Meier risk by a horizon, its Greenwood variance and the known count.

    Args:
        day: Days at risk of each entry, 1 or more.
        event: Whether the entry ended with the outcome.
        horizon: The horizon in days at risk.

    Returns:
        ``1 - S(horizon)`` (NaN when nobody is followed to the horizon and the curve has
        not reached 0 before), the Greenwood variance of ``S(horizon)``, and the number of
        entries whose status at the horizon is known (cases and controls).
    """
    if day.size == 0:
        return math.nan, math.nan, 0
    size = max(int(np.max(day)), horizon) + 2
    events = np.bincount(day, weights=event.astype(np.float64), minlength=size)[1 : horizon + 1]
    total = np.bincount(day, minlength=size).astype(np.float64)
    at_risk = np.cumsum(total[::-1])[::-1][1 : horizon + 1]
    case = event & (day <= horizon)
    known = int(np.count_nonzero(case | (day >= horizon)))
    hazard = np.divide(events, at_risk, out=np.zeros(horizon), where=at_risk > 0)
    survival = float(np.prod(1.0 - hazard))
    if survival > 0 and not (day >= horizon).any():
        return math.nan, math.nan, known
    free = at_risk - events
    terms = np.divide(events, at_risk * free, out=np.zeros(horizon), where=free > 0)
    return 1.0 - survival, survival * survival * float(terms.sum()), known


def survival_calibration_by_risk_group(
    risk: NDArray[np.float64],
    day: NDArray[np.int64],
    event: NDArray[np.bool_],
    horizon: int,
    confidence_level: float,
    *,
    _order: NDArray[np.int32 | np.intp] | None = None,
) -> dict[str, NDArray[np.float64] | NDArray[np.int64]]:
    """Return Kaplan-Meier observed against predicted risk in up to ten groups of risk.

    The groups are those of `calibration_by_risk_group`, cut at the deciles of the
    risk by the horizon. In each group the observed risk is the Kaplan-Meier risk by the
    horizon. Its interval is the Wilson interval at the effective sample size
    ``F (1 - F) / var`` (Dorey and Korn), with the Greenwood variance; when the variance
    is 0 (no outcome, or everyone with one) the effective size is the number of entries
    whose status at the horizon is known. Without censoring before the horizon the
    Greenwood variance is the binomial one, and the interval is the binary table's.

    Args:
        risk: Predicted risks by the horizon.
        day: Days at risk.
        event: Whether each entry ended with the outcome.
        horizon: The horizon in days at risk.
        confidence_level: Coverage of the interval.

    Returns:
        The columns of `calibration_by_risk_group`, with ``n_outcomes`` the entries
        with the outcome by the horizon and ``n_censored`` those censored before it.
    """
    if risk.size == 0:
        empty_i = np.zeros(0, dtype=np.int64)
        empty_f = np.zeros(0, dtype=np.float64)
        return {
            "risk_group": empty_i,
            "min_risk": empty_f,
            "max_risk": empty_f,
            "n": empty_i,
            "n_outcomes": empty_i,
            "n_censored": empty_i,
            "mean_risk": empty_f,
            "observed_risk": empty_f,
            "lower": empty_f,
            "upper": empty_f,
        }
    cuts = (
        _decile_cuts_from_sorted(risk, _order)
        if _order is not None
        else np.quantile(risk, np.arange(1, 10) / 10)
    )
    if (native := native_module()) is not None and hasattr(native, "survival_decile_calibration"):
        n_g, out_g, cen_g, rsum_g, min_g, max_g, obs_g, var_g, known_g = (
            native.survival_decile_calibration(
                np.ascontiguousarray(risk, dtype=np.float64),
                np.ascontiguousarray(day, dtype=np.int64),
                np.ascontiguousarray(event, dtype=np.bool_),
                int(horizon),
                np.ascontiguousarray(cuts, dtype=np.float64),
            )
        )
        keep = n_g > 0
        n_k = n_g[keep]
        obs_k = obs_g[keep]
        var_k = var_g[keep]
        known_k = known_g[keep]
        m = int(n_k.size)
        lower = np.full(m, np.nan)
        upper = np.full(m, np.nan)
        for k in range(m):
            f = float(obs_k[k])
            if not math.isfinite(f):
                continue
            variance = float(var_k[k])
            if variance > 0.0 and 0.0 < f < 1.0:
                effective = f * (1.0 - f) / variance
            else:
                effective = float(known_k[k])
            if effective > 0.0:
                lo, hi = wilson_interval(
                    np.array([f * effective]), np.array([effective]), confidence_level
                )
                lower[k], upper[k] = float(lo[0]), float(hi[0])
        return {
            "risk_group": np.arange(1, m + 1, dtype=np.int64),
            "min_risk": min_g[keep],
            "max_risk": max_g[keep],
            "n": n_k,
            "n_outcomes": out_g[keep],
            "n_censored": cen_g[keep],
            "mean_risk": rsum_g[keep] / n_k.astype(np.float64),
            "observed_risk": obs_k,
            "lower": lower,
            "upper": upper,
        }
    bucket = np.searchsorted(cuts, risk, side="left")
    n = np.bincount(bucket, minlength=10)
    ev_h = (event & (day <= horizon)).astype(np.float64)
    events = np.asarray(np.bincount(bucket, weights=ev_h, minlength=10), dtype=np.float64)
    risk_sum = np.asarray(np.bincount(bucket, weights=risk, minlength=10), dtype=np.float64)
    low = np.full(10, np.inf)
    high = np.full(10, -np.inf)
    np.minimum.at(low, bucket, risk)
    np.maximum.at(high, bucket, risk)
    keep = n > 0
    groups = np.flatnonzero(keep)
    m = int(groups.size)
    observed = np.full(m, np.nan)
    lower = np.full(m, np.nan)
    upper = np.full(m, np.nan)
    censored = np.zeros(m, dtype=np.int64)
    for k, g in enumerate(groups):
        rows = bucket == g
        censored[k] = int(np.count_nonzero(rows & ~event & (day < horizon)))
        f, variance, known = kaplan_meier_risk(day[rows], event[rows], horizon)
        if not math.isfinite(f):
            continue
        observed[k] = f
        if variance > 0 and 0.0 < f < 1.0:
            effective = f * (1.0 - f) / variance
        else:
            effective = float(known)
        if effective > 0:
            lo, hi = wilson_interval(
                np.array([f * effective]), np.array([effective]), confidence_level
            )
            lower[k], upper[k] = float(lo[0]), float(hi[0])
    n_k = n[keep].astype(np.float64)
    return {
        "risk_group": np.arange(1, m + 1, dtype=np.int64),
        "min_risk": low[keep],
        "max_risk": high[keep],
        "n": n[keep].astype(np.int64),
        "n_outcomes": events[keep].astype(np.int64),
        "n_censored": censored,
        "mean_risk": risk_sum[keep] / n_k,
        "observed_risk": observed,
        "lower": lower,
        "upper": upper,
    }


def survival_threshold_table(
    risk: NDArray[np.float64],
    case: NDArray[np.bool_],
    control: NDArray[np.bool_],
    weight: NDArray[np.float64],
    thresholds: NDArray[np.float64] | None = None,
) -> dict[str, NDArray[np.float64] | NDArray[np.int64]]:
    """Return the censoring-weighted confusion counts and net benefit at a horizon.

    An entry is flagged when its risk by the horizon is at least the threshold. The counts
    are estimated numbers of entries: each case and control counts with its censoring
    weight, so that the four add up to the number of entries and the cases to that number
    times the Kaplan-Meier risk. True and false positives are rounded to whole entries,
    false negatives and true negatives are the rounded totals minus them, so each row adds
    up to the same total. Sensitivity, specificity, the predictive values and net benefit
    are computed from the unrounded estimates; net benefit is ``TP / n - FP / n * t / (1 -
    t)`` with ``n`` the number of entries. The points (1 - specificity, sensitivity) lie on
    the ROC curve whose area is ``auc_at_horizon``. Without censoring before the horizon
    every weight is 1 and the table is the binary one.

    Args:
        risk: Predicted risks by the horizon.
        case: Entries with the outcome by the horizon.
        control: Entries known to be without the outcome at the horizon.
        weight: The censoring weight of each entry (0 for unknown status).
        thresholds: The thresholds; defaults to `THRESHOLD_GRID`.

    Returns:
        The columns of `threshold_table`.
    """
    t = THRESHOLD_GRID if thresholds is None else np.asarray(thresholds, dtype=np.float64)
    n = float(risk.size)
    t_sorted = t.size <= 1 or bool(np.all(t[1:] >= t[:-1]))
    t_order = None if t_sorted else np.argsort(t, kind="stable")
    t_work = t if t_order is None else t[t_order]

    def flagged(rows: NDArray[np.bool_]) -> tuple[NDArray[np.float64], float]:
        r_sub = risk[rows]
        w_sub = weight[rows]
        total = float(w_sub.sum())
        if t_work.size == 0:
            return np.zeros(0, dtype=np.float64), total
        b = np.searchsorted(t_work, r_sub, side="right")
        hist = np.asarray(
            np.bincount(b, weights=w_sub, minlength=t_work.size + 1), dtype=np.float64
        )
        out_s = np.cumsum(hist[:0:-1], dtype=np.float64)[::-1]
        if t_order is None:
            return out_s, total
        out = np.empty(t_work.size, dtype=np.float64)
        out[t_order] = out_s
        return out, total

    tp_w, cases = flagged(case)
    fp_w, controls = flagged(control)
    fn_w = cases - tp_w
    tn_w = controls - fp_w
    tp = np.rint(tp_w).astype(np.int64)
    fp = np.rint(fp_w).astype(np.int64)
    fn = int(np.rint(cases)) - tp
    tn = int(np.rint(controls)) - fp

    def ratio(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
        out: NDArray[np.float64] = np.full(t.size, np.nan)
        np.divide(a, b, out=out, where=b > 1e-12)
        return out

    if n > 0:
        net_benefit = tp_w / n - fp_w / n * t / (1.0 - t)
    else:
        net_benefit = np.full(t.size, np.nan)
    return {
        "threshold": t.copy(),
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn.astype(np.int64),
        "false_negatives": fn.astype(np.int64),
        "sensitivity": ratio(tp_w, tp_w + fn_w),
        "specificity": ratio(tn_w, tn_w + fp_w),
        "positive_predictive_value": ratio(tp_w, tp_w + fp_w),
        "negative_predictive_value": ratio(tn_w, tn_w + fn_w),
        "net_benefit": np.asarray(net_benefit, dtype=np.float64),
    }


class _Concordance:
    """Weighted pair counts for Harrell's and Uno's C without visiting the pairs.

    A pair is comparable when the earlier entry had the outcome on or before the last
    horizon and the other was followed longer, or was censored on the same day (it was
    then still without the outcome at the end of that day). Two outcomes on one day are
    not comparable. For each such earlier entry ``i``, `sums` gives the weighted
    number of comparable later entries with a lower risk (a tie counting one half), and of
    all comparable later entries.

    The order of follow-up is a key: twice the day, plus one if censored. A later entry
    has a larger key. "Larger key and lower risk" is counted bit by bit of the key: at
    each bit, entries whose keys agree above the bit form a block, and within a block an
    entry with the bit set is later than every entry without it. Remapping the largest
    key (typically complete follow-up without outcome) to the top power of two, skipping
    blocks without active events, and sorting active blocks by risk once leaves, per
    weighted call, one cumulative sum per bit over compact ``int32`` index arrays.
    """

    __slots__ = ("_event_key", "_events", "_key", "_levels", "_max_later", "_n_keys")

    def __init__(
        self,
        day: NDArray[np.int64],
        event: NDArray[np.bool_],
        risk: NDArray[np.float64],
        last: int,
    ) -> None:
        n = day.size
        native = native_module()
        if native is not None and n < 2**31 - 1 and hasattr(native, "build_concordance_native"):
            key_i32, n_keys, events_i64, event_key_i32, levels, max_later = (
                native.build_concordance_native(
                    np.ascontiguousarray(day, dtype=np.int64),
                    np.ascontiguousarray(event, dtype=np.bool_),
                    np.ascontiguousarray(risk, dtype=np.float64),
                    int(last),
                )
            )
            self._key = key_i32
            self._n_keys = int(n_keys)
            self._events = events_i64.astype(np.intp, copy=False)
            self._event_key = event_key_i32
            self._levels = levels
            self._max_later = int(max_later)
            return
        key = 2 * day.astype(np.int64) + (~event).astype(np.int64)
        keys, key_code = np.unique(key, return_inverse=True)
        key_code = key_code.reshape(-1).astype(np.int64)
        n_keys = int(keys.size)
        _, risk_code = np.unique(risk, return_inverse=True)
        risk_code = risk_code.reshape(-1)
        events = np.flatnonzero(event & (day <= last))
        # Order events by risk so cumulative gathers stay sequential.
        events = events[np.argsort(risk_code[events], kind="stable")]
        idx_dtype: type[np.int32] | type[np.intp] = np.int32 if n < 2**31 - 1 else np.intp
        self._key = key_code.astype(idx_dtype)
        self._n_keys = n_keys
        self._events = events
        self._event_key = key_code[events].astype(idx_dtype)

        # Isolate the top key (never the earlier member of any pair) on its own power-of-two bit.
        bit_code = key_code
        if n_keys >= 2:
            max_key = n_keys - 1
            b_top = max(max_key - 1, 0).bit_length()
            if max_key != (1 << b_top):
                bit_code = np.where(key_code == max_key, 1 << b_top, key_code)
        n_bits = int(np.max(bit_code)).bit_length() if n else 0

        levels: list[
            tuple[
                NDArray[np.int32 | np.intp],
                NDArray[np.int32 | np.intp] | None,
                NDArray[np.int32 | np.intp] | None,
                NDArray[np.int32 | np.intp],
                NDArray[np.int32 | np.intp] | None,
            ]
        ] = []
        max_later = 0
        n_events = events.size
        for level in range(n_bits):
            block = bit_code >> (level + 1)
            bit = (bit_code >> level) & 1
            active = np.flatnonzero(bit[events] == 0)
            if active.size == 0:
                continue
            active_blocks = np.unique(block[events[active]])
            blk_has_ev = np.zeros(int(np.max(block)) + 1, dtype=bool)
            blk_has_ev[active_blocks] = True
            keep_mask = blk_has_ev[block]
            if not bool(np.any(keep_mask & (bit == 1))):
                continue
            sub_idx = np.flatnonzero(keep_mask)
            sub_block = block[sub_idx]
            sub_risk = risk_code[sub_idx]
            sub_bit = bit[sub_idx]
            sub_order = np.lexsort((sub_risk, sub_block))
            ordered = sub_idx[sub_order]
            sorted_block = sub_block[sub_order]
            sorted_risk = sub_risk[sub_order]
            sub_n = ordered.size
            sub_pos = np.arange(sub_n, dtype=np.intp)
            new_block = np.ones(sub_n, dtype=bool)
            new_block[1:] = sorted_block[1:] != sorted_block[:-1]
            new_tie = new_block.copy()
            new_tie[1:] |= sorted_risk[1:] != sorted_risk[:-1]
            block_start = np.maximum.accumulate(np.where(new_block, sub_pos, 0))
            tie_start = np.maximum.accumulate(np.where(new_tie, sub_pos, 0))
            starts = np.flatnonzero(new_tie)
            tie_end = np.append(starts[1:], sub_n)[np.cumsum(new_tie) - 1]
            where = np.empty(n, dtype=np.intp)
            where[ordered] = sub_pos
            at = where[events[active]]
            later = sub_bit[sub_order] == 1
            before = np.concatenate([[0], np.cumsum(later)])
            later_rows = ordered[later].astype(idx_dtype)
            b_st = before[block_start[at]].astype(idx_dtype)
            t_st = before[tie_start[at]].astype(idx_dtype)
            t_en = before[tie_end[at]].astype(idx_dtype)
            max_later = max(max_later, later_rows.size)
            levels.append(
                (
                    later_rows,
                    None if active.size == n_events else active.astype(idx_dtype),
                    None if active_blocks.size == 1 else b_st,
                    t_st,
                    None if bool(np.array_equal(t_st, t_en)) else t_en,
                )
            )
        self._levels = levels
        self._max_later = max_later

    @property
    def events(self) -> NDArray[np.intp]:
        """The rows that can be the earlier entry of a pair."""
        return self._events

    def sums(self, w: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return, per earlier entry, the weighted later entries ranked below it, and all."""
        lower = np.zeros(self._events.size)
        cumulative = np.zeros(self._max_later + 1)
        for later_rows, active, b_st, t_st, t_en in self._levels:
            np.cumsum(w[later_rows], out=cumulative[1 : later_rows.size + 1])
            val = cumulative[t_st] if t_en is None else 0.5 * (cumulative[t_st] + cumulative[t_en])
            if b_st is not None:
                val = val - cumulative[b_st]
            if active is None:
                lower += val
            else:
                lower[active] += val
        by_key = np.bincount(self._key, weights=w, minlength=self._n_keys)
        later = np.cumsum(by_key[::-1])[::-1] - by_key
        return lower, later[self._event_key]


@dataclass(frozen=True, slots=True)
class _Horizon:
    """What one horizon needs, prepared once: masks, sort order and the fit's data."""

    horizon: int
    risk: NDArray[np.float64]
    case: NDArray[np.float64]
    control: NDArray[np.float64]
    order: NDArray[np.int32 | np.intp]
    starts: NDArray[np.int32 | np.intp]
    has_ties: bool
    brier_case: NDArray[np.float64]
    brier_control: NDArray[np.float64]
    case_rows: NDArray[np.int32 | np.intp]
    control_rows: NDArray[np.int32 | np.intp]
    case_x: NDArray[np.float64]
    control_x: NDArray[np.float64]
    case_x2: NDArray[np.float64]
    control_x2: NDArray[np.float64]
    case_expected: NDArray[np.float64]
    control_expected: NDArray[np.float64]
    extreme: int
    known_rows: NDArray[np.int32 | np.intp]
    smoother: SmoothedCalibration | None


@dataclass(frozen=True, slots=True)
class SurvivalEstimate:
    """One call of `SurvivalKernel.metrics`.

    Attributes:
        values: The metrics in the order of `SurvivalKernel.names`, NaN where
            undefined.
        reasons: Why a metric is NaN, by its position in ``values``.
        curves: The smoothed calibration curve on `CURVE_GRID` per horizon,
            shape ``(n_horizons, 101)``, NaN where not given; all NaN without smoothing.
    """

    values: NDArray[np.float64]
    reasons: dict[int, str]
    curves: NDArray[np.float64]


def _cloglog(risk: NDArray[np.float64]) -> NDArray[np.float64]:
    clipped = np.clip(risk, _RISK_CLIP, 1.0 - _RISK_CLIP)
    result: NDArray[np.float64] = np.log(-np.log1p(-clipped))
    return result


def _case_information(mu: NDArray[np.float64], em1: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return ``-d2/deta2 log(1 - exp(-mu))`` with ``mu = exp(eta)``, without cancellation.

    It is ``mu (mu e^mu - expm1(mu)) / expm1(mu)^2``; for small ``mu`` the bracket is
    taken from its series, ``mu^2/2 + mu^3/3 + mu^4/8 + mu^5/30``.
    """
    small = mu < 1e-2
    bracket = np.where(
        small,
        mu * mu * (0.5 + mu * (1.0 / 3.0 + mu * (0.125 + mu / 30.0))),
        mu * (em1 + 1.0) - em1,
    )
    with np.errstate(over="ignore", invalid="ignore"):
        info = mu * bracket / (em1 * em1)
    return np.where(np.isfinite(info), info, 0.0)


class SurvivalKernel:
    """The survival battery for one set of rows, prepared for repeated weighted calls.

    The censoring distribution is re-estimated from the weights in every call, so a
    bootstrap sample (the number of times each person was drawn) gets its own censoring
    weights. Everything that does not depend on the weights (sort orders by risk, the
    masks of cases and controls at each horizon, the concordance blocks) is prepared once.

    The metrics, in the order of `names`:

    - ``c_index``: Harrell's C. Comparable pairs as in `_Concordance`, earlier
      outcomes on or before the last horizon, ranking on the risk by the last horizon;
      tied risks count one half.
    - ``c_index_uno``: Uno's C over the same pairs, each weighted by ``1 / G(day-)^2`` of
      the earlier entry.
    - ``integrated_brier``: the Brier score at each day of the grid, integrated by the
      trapezoid rule and divided by the length of the grid (last day minus first).
    - At each horizon: ``auc_at_horizon`` (cumulative cases weighted, controls those
      still without the outcome), ``brier`` (censoring-weighted), ``brier_scaled``
      (against the Kaplan-Meier risk ``F``, whose Brier score is ``F (1 - F)``),
      ``observed_minus_expected`` (``F`` minus the mean risk),
      ``calibration_in_the_large`` and ``calibration_slope`` (a censoring-weighted binomial
      regression of the outcome by the horizon on the complementary log-log of the risk,
      with the complementary log-log link: the model of ``adjusted_risk(..., scale=
      "cloglog")``), and ``observed_expected_ratio`` (``n F`` over the sum of risks).
    - With ``smoothed``, then at each horizon ``ici``, ``e50`` and ``e90`` from the
      censoring-weighted loess curve of `SmoothedCalibration`.

    Args:
        day: Days at risk of each row, 1 or more.
        event: Whether each row ended with the outcome.
        risks: Risk by each horizon, shape ``(n, n_horizons)``.
        horizons: Increasing horizons in days at risk.
        grid_risks: Risk by each grid day, shape ``(n, n_grid)``, or ``None``.
        grid: The grid days.
        person_index: For each row, its person's position in the counts.
        smoothed: Whether to compute the smoothed calibration metrics and curves.
    """

    __slots__ = (
        "_concordance",
        "_day",
        "_event",
        "_event_day",
        "_event_idx",
        "_fits",
        "_grid",
        "_grid_case",
        "_grid_control",
        "_horizons",
        "_last_risk",
        "_native_cache",
        "_need_rows",
        "_person",
        "_point_done",
        "_prepared",
        "_rows",
        "_size",
        "_smoothed",
        "names",
    )

    def __init__(
        self,
        day: NDArray[np.int64],
        event: NDArray[np.bool_],
        risks: NDArray[np.float64],
        horizons: tuple[int, ...],
        grid_risks: NDArray[np.float64] | None = None,
        grid: tuple[int, ...] = (),
        person_index: NDArray[np.intp] | None = None,
        *,
        smoothed: bool = False,
    ) -> None:
        day = np.asarray(day, dtype=np.int64)
        event = np.asarray(event, dtype=bool)
        risks = np.asarray(risks, dtype=np.float64).reshape(day.size, len(horizons))
        n = day.size
        self._day = day
        self._event = event
        self._event_idx = np.flatnonzero(event)
        self._event_day = day[self._event_idx]
        if person_index is None:
            p_dtype: type[np.int32] | type[np.intp] = np.int32 if n < 2**31 - 1 else np.intp
            self._person: NDArray[np.int32 | np.intp] = np.arange(n, dtype=p_dtype)
        else:
            p_arr = np.asarray(person_index, dtype=np.intp)
            p_dtype = np.int32 if (p_arr.size == 0 or int(np.max(p_arr)) < 2**31 - 1) else np.intp
            self._person = p_arr.astype(p_dtype, copy=False)
        self._horizons = tuple(int(h) for h in horizons)
        self._size = max(int(np.max(day, initial=0)), self._horizons[-1], max(grid, default=0)) + 2
        self._smoothed = smoothed
        self._last_risk = np.ascontiguousarray(risks[:, -1])
        self._concordance = _Concordance(day, event, self._last_risk, self._horizons[-1])
        # Starting points of the calibration fits per horizon (intercept fit, slope fit);
        # the unweighted call replaces them with the point estimates.
        self._fits: list[tuple[float, tuple[float, float]]] = [
            (0.0, (0.0, 1.0)) for _ in self._horizons
        ]
        # Per horizon, the terms of the two fits' first step at those starting points,
        # one row per statistic, built lazily only when weighted/bootstrap calls run.
        self._rows: list[tuple[_Rows, _Rows] | None] = [None for _ in self._horizons]
        self._need_rows: list[bool] = [False for _ in self._horizons]
        self._point_done = False
        self._native_cache: tuple[Any, ...] | None = None
        names: list[tuple[str, int | None]] = [(name, None) for name in SURVIVAL_SCALARS]
        for h in self._horizons:
            names += [(name, h) for name in HORIZON_METRICS]
        if smoothed:
            for h in self._horizons:
                names += [(name, h) for name in SMOOTHED_METRICS]
        self.names: tuple[tuple[str, int | None], ...] = tuple(names)
        self._grid = tuple(int(g) for g in grid)
        if grid_risks is not None and self._grid:
            grid_risks = np.asarray(grid_risks, dtype=np.float64).reshape(n, len(self._grid))
            if (native := native_module()) is not None and hasattr(
                native, "build_survival_grid_brier"
            ):
                self._grid_case, self._grid_control = native.build_survival_grid_brier(
                    day,
                    event,
                    self._event_idx,
                    self._event_day,
                    self._grid,
                    np.ascontiguousarray(grid_risks, dtype=np.float64),
                )
            else:
                grid_arr = np.array(self._grid)[:, None]
                case_ev = self._event_day[None, :] <= grid_arr
                control = (~event[None, :] | (day[None, :] > grid_arr)) & (day[None, :] >= grid_arr)
                self._grid_case = np.where(case_ev, (1.0 - grid_risks[self._event_idx].T) ** 2, 0.0)
                self._grid_control = np.where(control, grid_risks.T**2, 0.0)
        else:
            self._grid = ()
            self._grid_case = np.zeros((0, n))
            self._grid_control = np.zeros((0, n))
        prepared: list[_Horizon] = []
        prev_order: NDArray[np.int32 | np.intp] | None = None
        for k, h in enumerate(self._horizons):
            hp = self._prepare(risks[:, k], h, prev_order=prev_order)
            prepared.append(hp)
            prev_order = hp.order
        self._prepared = prepared

    def _prepare(
        self,
        risk: NDArray[np.float64],
        h: int,
        *,
        prev_order: NDArray[np.int32 | np.intp] | None = None,
    ) -> _Horizon:
        risk = np.ascontiguousarray(risk, dtype=np.float64)
        day, event = self._day, self._event
        idx_dtype: type[np.int32] | type[np.intp] = np.int32 if risk.size < 2**31 - 1 else np.intp
        case = event & (day <= h)
        control = ~case & (day >= h)
        if prev_order is not None and risk.size > 0:
            rc = risk[prev_order]
            if risk.size <= 1 or bool(
                np.all(
                    (rc[1:] > rc[:-1]) | ((rc[1:] == rc[:-1]) & (prev_order[1:] > prev_order[:-1]))
                )
            ):
                order = prev_order
                sorted_risk = rc
            else:
                order = _argsort_f64_stable(risk).astype(idx_dtype, copy=False)
                sorted_risk = risk[order]
        else:
            order = _argsort_f64_stable(risk).astype(idx_dtype, copy=False)
            sorted_risk = risk[order]
        if risk.size:
            new_group = np.empty(risk.size, dtype=bool)
            new_group[0] = True
            np.not_equal(sorted_risk[1:], sorted_risk[:-1], out=new_group[1:])
            starts: NDArray[np.int32 | np.intp] = np.flatnonzero(new_group).astype(
                idx_dtype, copy=False
            )
        else:
            starts = np.zeros(0, dtype=idx_dtype)
        case_rows = np.flatnonzero(case).astype(idx_dtype, copy=False)
        control_rows = np.flatnonzero(control).astype(idx_dtype, copy=False)
        known_mask = case | control
        known = np.flatnonzero(known_mask).astype(idx_dtype, copy=False)
        case_risk = risk[case_rows]
        control_risk = risk[control_rows]
        case_clip = np.clip(case_risk, _RISK_CLIP, 1.0 - _RISK_CLIP)
        ctrl_clip = np.clip(control_risk, _RISK_CLIP, 1.0 - _RISK_CLIP)
        case_expected = -np.log1p(-case_clip)
        control_expected = -np.log1p(-ctrl_clip)
        case_x = np.log(case_expected)
        control_x = np.log(control_expected)
        if self._smoothed:
            ord_known = order[known_mask[order]]
            inv_known = np.empty(risk.size, dtype=idx_dtype)
            inv_known[known] = np.arange(known.size, dtype=idx_dtype)
            sm_order = inv_known[ord_known]
            smoother: SmoothedCalibration | None = SmoothedCalibration._from_sorted(
                risk[ord_known],
                case[ord_known].astype(np.float64),
                self._person[ord_known],
                order=sm_order,
            )
        else:
            smoother = None
        return _Horizon(
            horizon=h,
            risk=risk,
            case=case.astype(np.float64),
            control=control.astype(np.float64),
            order=order,
            starts=starts,
            has_ties=starts.size < risk.size,
            brier_case=np.where(case, (1.0 - risk) ** 2, 0.0),
            brier_control=np.where(control, risk**2, 0.0),
            case_rows=case_rows,
            control_rows=control_rows,
            case_x=case_x,
            control_x=control_x,
            case_x2=case_x * case_x,
            control_x2=control_x * control_x,
            case_expected=case_expected,
            control_expected=control_expected,
            extreme=(
                int(np.count_nonzero((case_risk <= _RISK_CLIP) | (case_risk >= 1.0 - _RISK_CLIP)))
                + int(
                    np.count_nonzero(
                        (control_risk <= _RISK_CLIP) | (control_risk >= 1.0 - _RISK_CLIP)
                    )
                )
            ),
            known_rows=known,
            smoother=smoother,
        )

    @property
    def horizons(self) -> tuple[int, ...]:
        """The horizons, in days at risk."""
        return self._horizons

    def support(self, k: int) -> NDArray[np.int64]:
        """Return the smoothed curve's support at horizon ``k``.

        The entries whose status at the horizon is known (with the outcome by then, or
        followed to it without), whose risk lies within half a grid step of each point.
        """
        smoother = self._prepared[k].smoother
        if smoother is None:
            return np.zeros(CURVE_GRID.size, dtype=np.int64)
        return smoother.support()

    def _ensure_rows(self) -> None:
        native = native_module()
        use_native = native is not None and hasattr(native, "build_cloglog_rows_native")
        for k, p in enumerate(self._prepared):
            if self._rows[k] is not None or not self._need_rows[k]:
                continue
            fi, (sa, sb) = self._fits[k]
            if use_native and native is not None:
                r_ic, r_in, r_sc, r_sn = native.build_cloglog_rows_native(
                    p.case_x, p.control_x, fi, sa, sb
                )
                self._rows[k] = ((r_ic, r_in), (r_sc, r_sn))
            else:
                self._rows[k] = (
                    _cloglog_intercept_rows(p.case_x, p.control_x, fi),
                    _cloglog_slope_rows(p.case_x, p.control_x, p.case_x2, p.control_x2, sa, sb),
                )

    def _build_native_cache(self, *, include_rows: bool = True) -> tuple[Any, ...]:
        if include_rows:
            self._ensure_rows()
        h_scalars = [
            (p.horizon, p.has_ties, p.extreme, fi, sa, sb)
            for p, (fi, (sa, sb)) in zip(self._prepared, self._fits, strict=True)
        ]
        h_arrays = []
        for p, rows in zip(self._prepared, self._rows, strict=True):
            if not include_rows or rows is None:
                r_ic, r_in, r_sc, r_sn = _EMPTY_ROWS_3, _EMPTY_ROWS_3, _EMPTY_ROWS_6, _EMPTY_ROWS_6
            else:
                (r_ic, r_in), (r_sc, r_sn) = rows
            part_a = (
                p.risk,
                p.case,
                p.control,
                p.order,
                p.starts,
                p.brier_case,
                p.brier_control,
                p.case_rows,
                p.control_rows,
            )
            part_b = (
                p.case_x,
                p.control_x,
                p.case_x2,
                p.control_x2,
                p.known_rows,
                r_ic,
                r_in,
                r_sc,
                r_sn,
            )
            h_arrays.append((part_a, part_b))
        h_smooth = (
            [
                (
                    s._risk,
                    s._y,
                    s._person,
                    s._order,
                    s._starts,
                    s._support_low,
                    s._support_high,
                )
                for p in self._prepared
                if (s := p.smoother) is not None
            ]
            if self._smoothed
            else None
        )
        return (
            self._concordance._key,
            self._concordance._events,
            self._concordance._event_key,
            self._concordance._n_keys,
            self._concordance._levels,
            self._concordance._max_later,
            self._grid,
            self._grid_case,
            self._grid_control,
            h_scalars,
            h_arrays,
            h_smooth,
        )

    def _native_spec(self) -> tuple[Any, ...] | None:
        """Return kernel arrays and scalars for batched native bootstrap, or ``None``."""
        if not self._point_done:
            return None
        cache = self._native_cache
        if cache is None:
            cache = self._build_native_cache()
            self._native_cache = cache
        return (
            self._person,
            self._day,
            self._event,
            self._event_idx,
            self._event_day,
            self._size,
            self._horizons,
            self._last_risk,
            *cache,
            self._smoothed,
        )

    def metrics(self, counts: NDArray[np.float64] | None = None) -> SurvivalEstimate:
        """Return the survival battery, NaN where undefined, with the reasons.

        The unweighted call (the point estimate) should come first: it stores the
        calibration fits that weighted calls start from. Weighted calls change nothing,
        so they may run in parallel threads.

        Args:
            counts: How many times each person was drawn, or ``None`` for the data as
                they are.

        Returns:
            The estimate, with the metrics in the order of `names`.
        """
        if (
            counts is None
            and (native := native_module()) is not None
            and hasattr(native, "survival_point_metrics")
        ):
            cache = self._build_native_cache(include_rows=False)
            (
                conc_key,
                conc_events,
                conc_event_key,
                conc_n_keys,
                conc_levels,
                max_later,
                grid,
                grid_case,
                grid_control,
                h_scalars,
                h_arrays,
                h_smooth,
            ) = cache
            out_values, codes, missing_day, curves, fits = native.survival_point_metrics(
                self._person,
                self._day,
                self._event,
                self._event_idx,
                self._event_day,
                self._size,
                self._horizons,
                self._last_risk,
                conc_key,
                conc_events,
                conc_event_key,
                conc_n_keys,
                conc_levels,
                max_later,
                grid,
                grid_case,
                grid_control,
                h_scalars,
                h_arrays,
                h_smooth,
                self._smoothed,
                CURVE_GRID,
            )
            self._fits = [(float(fi), (float(sa), float(sb))) for _, fi, sa, sb in fits]
            self._need_rows = [bool(flag) for flag, _, _, _ in fits]
            self._rows = [None for _ in self._horizons]
            self._point_done = True
            self._native_cache = None
            return SurvivalEstimate(
                out_values,
                _decode_survival_reasons(codes, self._horizons, int(missing_day), self._smoothed),
                curves,
            )
        if counts is not None and self._point_done and (native := native_module()) is not None:
            cache = self._native_cache
            if cache is None:
                cache = self._build_native_cache()
                self._native_cache = cache
            counts_arr = np.ascontiguousarray(counts, dtype=np.float64)
            (
                conc_key,
                conc_events,
                conc_event_key,
                conc_n_keys,
                conc_levels,
                max_later,
                grid,
                grid_case,
                grid_control,
                h_scalars,
                h_arrays,
                h_smooth,
            ) = cache
            out_values, codes, missing_day, curves = native.survival_metrics_weighted(
                counts_arr,
                self._person,
                self._day,
                self._event,
                self._event_idx,
                self._event_day,
                self._size,
                self._horizons,
                self._last_risk,
                conc_key,
                conc_events,
                conc_event_key,
                conc_n_keys,
                conc_levels,
                max_later,
                grid,
                grid_case,
                grid_control,
                h_scalars,
                h_arrays,
                h_smooth,
                self._smoothed,
                CURVE_GRID,
            )
            return SurvivalEstimate(
                out_values,
                _decode_survival_reasons(codes, self._horizons, int(missing_day), self._smoothed),
                curves,
            )
        values = np.full(len(self.names), np.nan)
        reasons: dict[int, str] = {}
        curves = np.full((len(self._horizons), CURVE_GRID.size), np.nan)
        n = self._day.size
        w = np.ones(n) if counts is None else np.asarray(counts, dtype=np.float64)[self._person]
        total = float(w.sum())
        if not total > 0:
            for j in range(len(self.names)):
                reasons[j] = "There are no entries to evaluate."
            return SurvivalEstimate(values, reasons, curves)
        survival, censoring, at_risk = _censoring_curves_from_events(
            self._day, self._event_day, w[self._event_idx], w, self._size
        )
        at_day = censoring[self._day]
        inverse = np.divide(1.0, at_day, out=np.zeros(n), where=at_day > 0)
        self._concordance_metrics(w, censoring, values, reasons)
        u_events = w[self._event_idx] * inverse[self._event_idx]
        self._integrated_brier(w, u_events, total, survival, censoring, at_risk, values, reasons)
        per = len(HORIZON_METRICS)
        smoothed_base = len(SURVIVAL_SCALARS) + len(self._horizons) * per
        for k, prepared in enumerate(self._prepared):
            base = len(SURVIVAL_SCALARS) + k * per
            h = prepared.horizon
            positions = list(range(base, base + per))
            if self._smoothed:
                positions += list(range(smoothed_base + 3 * k, smoothed_base + 3 * k + 3))
            if (survival[h] > 0 or not censoring[h] > 0) and not at_risk[h] > 0:
                why = (
                    f"Nobody among these entries is followed to day {h} at risk, so "
                    "nothing can be estimated at this horizon."
                )
                for j in positions:
                    reasons[j] = why
                continue
            factor = prepared.case * inverse + prepared.control / censoring[h]
            out, why_at = self._horizon_metrics(
                k, prepared, w, w * factor, total, 1.0 - float(survival[h]), counts is None
            )
            values[base : base + per] = out
            for j, text in why_at.items():
                reasons[base + j] = text
            if prepared.smoother is not None:
                smoothed, curve, why_smooth = prepared.smoother.estimate(
                    counts, factor[prepared.known_rows]
                )
                values[smoothed_base + 3 * k : smoothed_base + 3 * k + 3] = smoothed
                curves[k] = curve
                if why_smooth is not None:
                    for j in range(3):
                        reasons[smoothed_base + 3 * k + j] = why_smooth
        if counts is None:
            self._point_done = True
            self._native_cache = None
        return SurvivalEstimate(values, reasons, curves)

    def _concordance_metrics(
        self,
        w: NDArray[np.float64],
        censoring: NDArray[np.float64],
        values: NDArray[np.float64],
        reasons: dict[int, str],
    ) -> None:
        last = self._horizons[-1]
        drawn = self._last_risk[w > 0]
        events = self._concordance.events
        we = w[events]
        why: str | None = None
        if np.min(drawn) == np.max(drawn):
            why = f"Every entry has the same risk by day {last}, so entries cannot be ranked."
        elif not we.sum() > 0:
            why = f"No entry has the outcome by day {last} at risk, so no pair can be compared."
        else:
            lower, later = self._concordance.sums(w)
            denominator = _dot(we, later)
            if not denominator > 0:
                why = (
                    f"No entry with the outcome by day {last} at risk has another entry "
                    "followed longer, so no pair can be compared."
                )
            else:
                values[0] = _dot(we, lower) / denominator
                g = censoring[self._day[events]]
                v = np.divide(we, g * g, out=np.zeros(we.size), where=g > 0)
                values[1] = _dot(v, lower) / _dot(v, later)
        if why is not None:
            reasons[0] = why
            reasons[1] = why

    def _integrated_brier(
        self,
        w: NDArray[np.float64],
        u: NDArray[np.float64],
        total: float,
        survival: NDArray[np.float64],
        censoring: NDArray[np.float64],
        at_risk: NDArray[np.float64],
        values: NDArray[np.float64],
        reasons: dict[int, str],
    ) -> None:
        j = SURVIVAL_SCALARS.index("integrated_brier")
        if not self._grid:
            reasons[j] = (
                "These predictions carry no grid of days at risk, so the Brier score "
                "cannot be integrated."
            )
            return
        if len(self._grid) < 2:
            reasons[j] = (
                "The grid of these predictions has one day; integrating the Brier score "
                "needs at least two."
            )
            return
        grid = np.asarray(self._grid)
        missing = grid[((survival[grid] > 0) | ~(censoring[grid] > 0)) & ~(at_risk[grid] > 0)]
        if missing.size:
            reasons[j] = (
                f"Nobody among these entries is followed to day {int(missing[0])} at risk, "
                "a day of the grid, so the Brier score cannot be integrated."
            )
            return
        scores = ((self._grid_case @ u) + (self._grid_control @ w) / censoring[grid]) / total
        area = float(np.sum((scores[1:] + scores[:-1]) / 2.0 * np.diff(grid)))
        values[j] = area / float(grid[-1] - grid[0])

    def _horizon_metrics(
        self,
        k: int,
        p: _Horizon,
        w: NDArray[np.float64],
        weight: NDArray[np.float64],
        total: float,
        f: float,
        store: bool,
    ) -> tuple[NDArray[np.float64], dict[int, str]]:
        """Return the metrics at one horizon; ``weight`` is ``w`` times the censoring weight."""
        h = p.horizon
        out = np.full(len(HORIZON_METRICS), np.nan)
        why: dict[int, str] = {}
        pos = (weight * p.case)[p.order]
        neg = (w * p.control)[p.order]
        cases = float(pos.sum())
        controls = float(neg.sum())
        if p.has_ties:
            pos_g = np.add.reduceat(pos, p.starts)
            neg_g = np.add.reduceat(neg, p.starts)
        else:
            pos_g, neg_g = pos, neg
        constant = int(np.count_nonzero((pos_g + neg_g) > 0)) < 2
        one_class: str | None = None
        if not cases > 0:
            one_class = f"No entry has the outcome by day {h} at risk."
        elif not controls > 0:
            one_class = f"Every entry followed to day {h} at risk has the outcome by then."

        if one_class is not None:
            why[0] = one_class
        elif constant:
            why[0] = f"Every entry has the same risk by day {h}, so entries cannot be ranked."
        else:
            below = np.cumsum(neg_g)
            below -= 0.5 * neg_g
            out[0] = _dot(pos_g, below) / (cases * controls)

        brier = (_dot(p.brier_case, weight) + _dot(p.brier_control, weight)) / total
        out[1] = brier
        reference = f * (1.0 - f)
        if reference > 0:
            out[2] = 1.0 - brier / reference
        else:
            why[2] = (
                f"{one_class or 'The Kaplan-Meier risk is 0 or 1.'} The Brier score of the "
                "Kaplan-Meier risk is 0, so it cannot be scaled."
            )
        expected = _dot(w, p.risk)
        out[3] = f - expected / total
        if expected > 0:
            out[6] = f * total / expected
        else:
            why[6] = f"Every risk by day {h} is 0, so no outcomes are expected."

        if one_class is not None:
            text = f"{one_class} A complementary log-log recalibration has no finite solution."
            why[4] = why[5] = text
            return out, why
        if p.extreme:
            many = "Every entry has" if p.extreme == p.known_rows.size else "Some entries have"
            text = (
                f"{many} a risk of exactly 0 or 1 (within 1e-12) by day {h}, which has no "
                "complementary log-log; a calibration fit would depend on where such risks "
                "are clipped rather than on the data."
            )
            why[4] = why[5] = text
            return out, why
        data = (
            p.case_x,
            weight[p.case_rows],
            p.control_x,
            weight[p.control_rows],
            p.case_x2,
            p.control_x2,
        )
        start_intercept, start_slope = self._fits[k]
        if not store and self._rows[k] is None and self._need_rows[k]:
            self._ensure_rows()
        rows = None if store else self._rows[k]
        if store:
            hazard = _dot(data[1], p.case_expected) + _dot(data[3], p.control_expected)
            start_intercept = math.log(cases / hazard) if hazard > 0 else 0.0
        intercept = _fit_cloglog_intercept(
            data,
            start_intercept,
            precise=store,
            first=None if rows is None else _first_intercept_state(rows[0], data),
        )
        if intercept.reason is None:
            out[4] = intercept.intercept
        else:
            why[4] = intercept.reason
        if constant:
            why[5] = f"Every entry has the same risk by day {h}, so the slope cannot be estimated."
            fitted_slope = start_slope
        else:
            if store:
                a0 = intercept.intercept if intercept.reason is None else 0.0
                start_slope = (a0, 1.0)
            slope = _fit_cloglog_slope(
                data,
                start_slope,
                precise=store,
                first=None if rows is None else _first_slope_state(rows[1], data),
            )
            if slope.reason is None:
                out[5] = slope.slope
                fitted_slope = (slope.intercept, slope.slope)
            else:
                why[5] = slope.reason
                fitted_slope = start_slope
        if store:
            fitted_intercept = intercept.intercept if intercept.reason is None else 0.0
            self._fits[k] = (fitted_intercept, fitted_slope)
            self._need_rows[k] = True
            self._rows[k] = None
        return out, why

    def recalibration(
        self,
        k: int,
        counts: NDArray[np.float64] | None = None,
        *,
        method: Literal["intercept", "slope"],
    ) -> tuple[float, float, str | None]:
        """Fit the complementary log-log recalibration at horizon ``k`` and return it.

        The same fits as ``calibration_in_the_large`` and ``calibration_slope``:
        ``"intercept"`` fits ``cloglog(P(outcome by h)) = a + cloglog(risk)``,
        ``"slope"`` fits ``a + b * cloglog(risk)``, both weighted for censoring, with the
        censoring distribution estimated from the weighted rows. Nothing is stored.

        Args:
            k: The position of the horizon.
            counts: How many times each person counts; ``None`` counts everyone once.
            method: ``"intercept"`` (slope fixed at 1) or ``"slope"``.

        Returns:
            The intercept, the slope (1 for ``"intercept"``) and ``None``; or NaN, NaN
            and the reason the fit failed.
        """
        p = self._prepared[k]
        n = self._day.size
        w = np.ones(n) if counts is None else np.asarray(counts, dtype=np.float64)[self._person]
        survival, censoring, at_risk = _censoring_curves_from_events(
            self._day, self._event_day, w[self._event_idx], w, self._size
        )
        if (survival[p.horizon] > 0 or not censoring[p.horizon] > 0) and not at_risk[p.horizon] > 0:
            return math.nan, math.nan, f"Nobody is followed to day {p.horizon} at risk."
        at_day = censoring[self._day]
        inverse = np.divide(1.0, at_day, out=np.zeros(n), where=at_day > 0)
        weight = w * (p.case * inverse + p.control / censoring[p.horizon])
        data = (
            p.case_x,
            weight[p.case_rows],
            p.control_x,
            weight[p.control_rows],
            p.case_x2,
            p.control_x2,
        )
        cases, controls = float(data[1].sum()), float(data[3].sum())
        if not (cases > 0 and controls > 0):
            return math.nan, math.nan, "A recalibration needs entries with and without the outcome."
        if method == "slope":
            known = np.concatenate([p.case_x[data[1] > 0], p.control_x[data[3] > 0]])
            if np.min(known) == np.max(known):
                return (
                    math.nan,
                    math.nan,
                    "Every entry has the same risk, so the slope cannot be estimated.",
                )
        if p.extreme:
            return math.nan, math.nan, "Some entries have a risk of exactly 0 or 1."
        hazard = _dot(data[1], p.case_expected) + _dot(data[3], p.control_expected)
        a0 = math.log(cases / hazard) if hazard > 0 else 0.0
        fit = _fit_cloglog_intercept(data, a0, precise=True)
        if method == "intercept" or fit.reason is not None:
            return fit.intercept, 1.0 if fit.reason is None else math.nan, fit.reason
        fit = _fit_cloglog_slope(data, (fit.intercept, 1.0), precise=True)
        return fit.intercept, fit.slope, fit.reason


_Array = NDArray[np.float64]
_CloglogData = tuple[_Array, _Array, _Array, _Array, _Array, _Array]
"""Case/control complementary log-log risks, weights, and squared risks."""
_Rows = tuple[_Array, _Array]


def _cloglog_intercept_state(data: _CloglogData, a: float) -> tuple[float, float, float]:
    """Log-likelihood, gradient and (negated) Hessian of the cloglog intercept fit at ``a``."""
    xc, wc, xn, wn, _, _ = data
    mu_c = np.exp(np.clip(a + xc, -700.0, 5.0))
    em1 = np.expm1(mu_c)
    mu_n = np.exp(np.clip(a + xn, -700.0, 100.0))
    rc = wc * (mu_c / em1)
    vc = wc * _case_information(mu_c, em1)
    vn_sum = _dot(wn, mu_n)
    return (
        _dot(wc, np.log(em1) - mu_c) - vn_sum,
        float(rc.sum()) - vn_sum,
        float(vc.sum()) + vn_sum,
    )


def _cloglog_slope_state(
    data: _CloglogData, a: float, b: float
) -> tuple[float, float, float, float, float, float]:
    """Log-likelihood, gradient and (negated) Hessian of the cloglog fit at ``(a, b)``.

    ``P(case) = 1 - exp(-exp(a + b x))``. A case adds ``log(1 - exp(-mu))``, a control
    ``-mu``, with ``mu = exp(a + b x)``, each times its weight.
    """
    xc, wc, xn, wn, xc2, xn2 = data
    mu_c = np.exp(np.clip(a + b * xc, -700.0, 5.0))
    em1 = np.expm1(mu_c)
    mu_n = np.exp(np.clip(a + b * xn, -700.0, 100.0))
    rc = wc * (mu_c / em1)
    vc = wc * _case_information(mu_c, em1)
    vn = wn * mu_n
    vn_sum = float(vn.sum())
    vn_x = _dot(vn, xn)
    return (
        _dot(wc, np.log(em1) - mu_c) - vn_sum,
        float(rc.sum()) - vn_sum,
        _dot(rc, xc) - vn_x,
        float(vc.sum()) + vn_sum,
        _dot(vc, xc) + vn_x,
        _dot(vc, xc2) + _dot(vn, xn2),
    )


def _cloglog_intercept_rows(xc: _Array, xn: _Array, a: float) -> _Rows:
    """Return the per-entry terms of `_cloglog_intercept_state` at ``a``."""
    mu_c = np.exp(np.clip(a + xc, -700.0, 5.0))
    em1 = np.expm1(mu_c)
    score = mu_c / em1
    info = _case_information(mu_c, em1)
    mu_n = np.exp(np.clip(a + xn, -700.0, 100.0))
    cases = np.stack([np.log(em1) - mu_c, score, info])
    controls = np.stack([-mu_n, -mu_n, mu_n])
    return cases, controls


def _cloglog_slope_rows(
    xc: _Array, xn: _Array, xc2: _Array, xn2: _Array, a: float, b: float
) -> _Rows:
    """Return the per-entry terms of `_cloglog_slope_state` at ``(a, b)``."""
    mu_c = np.exp(np.clip(a + b * xc, -700.0, 5.0))
    em1 = np.expm1(mu_c)
    score = mu_c / em1
    info = _case_information(mu_c, em1)
    mu_n = np.exp(np.clip(a + b * xn, -700.0, 100.0))
    cases = np.stack([np.log(em1) - mu_c, score, score * xc, info, info * xc, info * xc2])
    controls = np.stack([-mu_n, -mu_n, -mu_n * xn, mu_n, mu_n * xn, mu_n * xn2])
    return cases, controls


def _first_intercept_state(rows: _Rows, data: _CloglogData) -> tuple[float, float, float]:
    """Return `_cloglog_intercept_state` at the rows' starting point from weights alone."""
    sums = rows[0] @ data[1] + rows[1] @ data[3]
    return float(sums[0]), float(sums[1]), float(sums[2])


def _first_slope_state(
    rows: _Rows, data: _CloglogData
) -> tuple[float, float, float, float, float, float]:
    """Return `_cloglog_slope_state` at the rows' starting point from the weights alone."""
    sums = rows[0] @ data[1] + rows[1] @ data[3]
    return (
        float(sums[0]),
        float(sums[1]),
        float(sums[2]),
        float(sums[3]),
        float(sums[4]),
        float(sums[5]),
    )


def _fit_cloglog_intercept(
    data: _CloglogData,
    start: float,
    *,
    precise: bool,
    first: tuple[float, float, float] | None = None,
) -> _Fit:
    """Censoring-weighted cloglog binomial regression with slope fixed at 1."""
    a = start
    state = _cloglog_intercept_state(data, a) if first is None else first
    tolerance = _TOLERANCE if precise else _ACCEPT_STEP
    for _ in range(_MAX_ITERATIONS):
        ll, g0, h00 = state
        if not h00 > 0:
            break
        da = g0 / h00
        if abs(da) < tolerance * (2.0 + abs(a)):
            return _Fit(a + da, 1.0, None)
        for _ in range(_MAX_HALVINGS):
            new = _cloglog_intercept_state(data, a + da)
            if new[0] >= ll - 1e-12 * abs(ll):
                break
            da /= 2.0
        else:
            break
        a += da
        state = new
        if not abs(a) < _MAX_COEFFICIENT:
            break
    return _Fit(np.nan, 1.0, "The complementary log-log recalibration did not converge.")


def _fit_cloglog_slope(
    data: _CloglogData,
    start: tuple[float, float],
    *,
    precise: bool,
    first: tuple[float, float, float, float, float, float] | None = None,
) -> _Fit:
    """Censoring-weighted binomial regression with the complementary log-log link.

    Newton's method with step halving, as the logistic fits of `BinaryKernel`:
    the log-likelihood is concave in ``(a, b)``.
    """
    xc, wc, xn, wn, _, _ = data
    x_pos, x_neg = xc[wc > 0], xn[wn > 0]
    if (
        x_pos.size > 0
        and x_neg.size > 0
        and (np.max(x_neg) <= np.min(x_pos) or np.max(x_pos) <= np.min(x_neg))
    ):
        return _Fit(
            np.nan,
            np.nan,
            "The complementary log-log recalibration did not converge: one risk "
            "threshold separates the entries with the outcome from those without it, "
            "so the slope has no finite value.",
        )
    a, b = start
    state = _cloglog_slope_state(data, a, b) if first is None else first
    tolerance = _TOLERANCE if precise else _ACCEPT_STEP
    for _ in range(_MAX_ITERATIONS):
        ll, g0, g1, h00, h01, h11 = state
        det = h00 * h11 - h01 * h01
        if not det > 1e-300:
            break
        da = (h11 * g0 - h01 * g1) / det
        db = (h00 * g1 - h01 * g0) / det
        if abs(da) + abs(db) < tolerance * (1.0 + abs(a) + abs(b)):
            return _Fit(a + da, b + db, None)
        for _ in range(_MAX_HALVINGS):
            new = _cloglog_slope_state(data, a + da, b + db)
            if new[0] >= ll - 1e-12 * abs(ll):
                break
            da /= 2.0
            db /= 2.0
        else:
            break
        a += da
        b += db
        state = new
        if not (abs(a) < _MAX_COEFFICIENT and abs(b) < _MAX_COEFFICIENT):
            break
    return _Fit(np.nan, np.nan, "The complementary log-log recalibration did not converge.")
