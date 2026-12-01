"""The fitted state of a Cox model: coefficients and a Breslow cumulative baseline hazard.

Cyclops fits the coefficients (``prognos._backends.cyclops.fit_cox``). The baseline
hazard, the risks by horizon and saving are done here with NumPy, so that a saved model
needs nothing else to predict.

The risk of the outcome by horizon ``t`` (in days at risk, the first day at risk being
day 1) for a person with linear predictor ``x'b`` is ``1 - exp(-H0(t) exp(x'b))``, where
``H0`` is the cumulative baseline hazard: the hazard of a person whose covariates are
all zero after preprocessing. ``H0`` is a step function that rises on the days an
outcome occurred in the training rows. It is known up to the longest follow-up in the
training rows and is never extrapolated beyond it.
"""

from __future__ import annotations

import itertools
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from prognos._engine.native import csr_matvec
from prognos._engine.parquet import read_parquet, write_parquet
from prognos._errors import DataError, SpecError, check_format, message
from prognos.extend import Features, FittedEstimator, LinearWeights

if TYPE_CHECKING:
    import pyarrow as pa
    from numpy.typing import NDArray

__all__ = [
    "BaselineHazard",
    "CoxFitted",
    "breslow",
    "linear_predictor",
    "load_cox",
    "partial_log_likelihood",
]

_FORMAT_VERSION = (1, 0)
_FORMAT = "prognos.cox/{}.{}".format(*_FORMAT_VERSION)
_MAX_BINCOUNT_DAY = 100_000
_MAX_LINEAR_SPAN = 600.0


def _can_use_day_bincount(days: NDArray[np.int64], score: NDArray[np.float64]) -> bool:
    """Return whether ``days`` and ``score`` allow overflow-free ``np.bincount`` aggregation."""
    if days.size == 0 or days.size != score.size:
        return False
    if int(np.min(days)) < 0 or int(np.max(days)) > _MAX_BINCOUNT_DAY:
        return False
    lo = float(np.min(score))
    hi = float(np.max(score))
    return bool(np.isfinite(lo) and np.isfinite(hi) and (hi - lo) < _MAX_LINEAR_SPAN)


def _day_at_risk_sums(
    days: NDArray[np.int64], score: NDArray[np.float64]
) -> tuple[int, float, NDArray[np.float64]]:
    """Return ``(max_day, shift, sum(exp(score - shift)) at risk by day)`` using ``np.bincount``."""
    max_d = int(np.max(days))
    mid = 0.5 * (float(np.min(score)) + float(np.max(score)))
    sum_by_day = np.bincount(days, weights=np.exp(score - mid), minlength=max_d + 1)
    at_risk_sum = np.cumsum(sum_by_day[::-1])[::-1]
    return max_d, mid, np.asarray(at_risk_sum, dtype=np.float64)


def _log_risk_set(
    days: NDArray[np.int64], score: NDArray[np.float64]
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Return days sorted ascending and ``log sum exp(score)`` over everyone at risk."""
    order = np.argsort(days, kind="stable")
    sorted_days = days[order]
    sorted_score = np.asarray(score[order], dtype=np.float64)
    log_at_risk = np.logaddexp.accumulate(sorted_score[::-1])[::-1]
    return sorted_days, np.asarray(log_at_risk, dtype=np.float64)


def breslow(
    days: NDArray[np.int64], outcome: NDArray[np.bool_], linear: NDArray[np.float64]
) -> BaselineHazard:
    """Return the Breslow estimate of the cumulative baseline hazard.

    At each day ``t`` on which ``d`` outcomes occurred, the hazard rises by ``d`` divided
    by the sum of ``exp(x'b)`` over everyone still at risk on that day (days at risk at
    least ``t``, so people whose follow-up ends on ``t`` without the outcome count).
    Tied days are handled the Breslow way, as Cyclops fits them.

    Args:
        days: Days at risk of each training row, to the outcome or the end of follow-up.
        outcome: True where the outcome occurred.
        linear: The linear predictor of each row under the fitted coefficients.

    Returns:
        The baseline hazard, known up to the longest follow-up of the rows.
    """
    days = np.asarray(days, dtype=np.int64)
    outcome = np.asarray(outcome, dtype=np.bool_)
    linear = np.asarray(linear, dtype=np.float64)
    if _can_use_day_bincount(days, linear):
        max_d, mid, at_risk_sum = _day_at_risk_sums(days, linear)
        ev_counts = np.bincount(days[outcome], minlength=max_d + 1)
        event_days = np.flatnonzero(ev_counts).astype(np.int64)
        log_at_risk_ev = mid + np.log(at_risk_sum[event_days])
        with np.errstate(over="ignore"):
            increments = ev_counts[event_days] * np.exp(-log_at_risk_ev)
        cumulative = np.cumsum(increments)
        if len(event_days) == 0 or max_d > int(event_days[-1]):
            # The last day of follow-up, so that the table shows how far it is known.
            event_days = np.append(event_days, max_d)
            cumulative = np.append(cumulative, cumulative[-1] if len(cumulative) else 0.0)
        return BaselineHazard(event_days, cumulative.astype(np.float64))
    sorted_days, log_at_risk = _log_risk_set(days, linear)
    event_days, events = np.unique(days[outcome], return_counts=True)
    first = np.searchsorted(sorted_days, event_days, side="left")
    with np.errstate(over="ignore"):
        increments = events * np.exp(-log_at_risk[first])
    cumulative = np.cumsum(increments)
    last = int(sorted_days[-1]) if len(sorted_days) else 0
    if len(event_days) == 0 or last > int(event_days[-1]):
        # The last day of follow-up, so that the table shows how far it is known.
        event_days = np.append(event_days, last)
        cumulative = np.append(cumulative, cumulative[-1] if len(cumulative) else 0.0)
    return BaselineHazard(event_days.astype(np.int64), cumulative.astype(np.float64))


class BaselineHazard:
    """A cumulative baseline hazard: a step function of days at risk.

    ``days`` are increasing; the hazard is ``cumulative[i]`` from ``days[i]`` up to the
    day before ``days[i + 1]``, and 0 before ``days[0]``. It is known up to the last of
    ``days``.
    """

    __slots__ = ("_cumulative", "_days")

    def __init__(self, days: NDArray[np.int64], cumulative: NDArray[np.float64]) -> None:
        self._days = np.asarray(days, dtype=np.int64).copy()
        self._cumulative = np.asarray(cumulative, dtype=np.float64).copy()
        self._days.flags.writeable = False
        self._cumulative.flags.writeable = False

    @classmethod
    def from_mapping(cls, values: Mapping[int, float]) -> BaselineHazard:
        """Build it from a mapping of day at risk to cumulative hazard, checking each value.

        Raises:
            SpecError: If a day is not a positive whole number, a hazard is negative or
                not finite, or the hazard falls from one day to a later one.
        """
        from prognos._errors import is_int, is_number

        pairs = list(values.items()) if isinstance(values, Mapping) else []
        bad = [
            (day, hazard)
            for day, hazard in pairs
            if not is_int(day)
            or int(day) < 1
            or not is_number(hazard)
            or not np.isfinite(float(hazard))
            or float(hazard) < 0
        ]
        if not pairs or bad:
            raise SpecError(
                message(
                    "Model.from_coefficients got an invalid baseline_hazard.",
                    "It maps whole days at risk (from 1) to the cumulative baseline hazard "
                    "by that day, which is never negative and never falls.",
                    "Pass a mapping such as {365: 0.012, 730: 0.025}.",
                    bad or values,
                )
            )
        ordered = sorted((int(d), float(h)) for d, h in pairs)
        falling = [(a, b) for a, b in itertools.pairwise(ordered) if b[1] < a[1]]
        if falling:
            raise SpecError(
                message(
                    "Model.from_coefficients got an invalid baseline_hazard.",
                    "It maps whole days at risk (from 1) to the cumulative baseline hazard "
                    "by that day, which is never negative and never falls.",
                    "Pass a mapping such as {365: 0.012, 730: 0.025}.",
                    falling,
                )
            )
        days = np.array([day for day, _ in ordered], dtype=np.int64)
        return cls(days, np.array([hazard for _, hazard in ordered], dtype=np.float64))

    @property
    def days(self) -> NDArray[np.int64]:
        """The days at risk at which the hazard is given, increasing."""
        return self._days

    @property
    def cumulative(self) -> NDArray[np.float64]:
        """The cumulative baseline hazard by each of `days`."""
        return self._cumulative

    @property
    def last_day(self) -> int:
        """The last day at risk the hazard is known for."""
        return int(self._days[-1]) if len(self._days) else 0

    def at(self, horizons: Sequence[int]) -> NDArray[np.float64]:
        """Return the cumulative baseline hazard by each horizon.

        Raises:
            DataError: If a horizon is beyond `last_day`.
        """
        items = list(horizons)
        bad = [
            h
            for h in items
            if isinstance(h, (bool, np.bool_)) or not isinstance(h, (int, np.integer)) or int(h) < 1
        ]
        if bad:
            raise SpecError(
                message(
                    "Horizons must be whole days at risk from 1.",
                    "Horizon h means by the end of the h-th day at risk.",
                    "Pass positive integers of days.",
                    bad,
                )
            )
        asked = np.asarray([int(h) for h in items], dtype=np.int64)
        beyond = asked[asked > self.last_day]
        if len(beyond):
            raise DataError(
                message(
                    f"A risk was asked for by day {int(beyond[0])} at risk, beyond the "
                    f"follow-up the model's baseline hazard covers, which ends on day "
                    f"{self.last_day}.",
                    "A Cox model knows the baseline hazard only up to the longest follow-up "
                    "among the people it was fitted on; a risk beyond it would be a guess.",
                    f"Ask for horizons up to {self.last_day} days at risk.",
                    sorted(set(beyond.tolist())),
                )
            )
        position = np.searchsorted(self._days, asked, side="right") - 1
        values = np.where(position >= 0, self._cumulative[np.maximum(position, 0)], 0.0)
        return np.asarray(values, dtype=np.float64)

    def risk(self, linear: NDArray[np.float64], horizons: Sequence[int]) -> NDArray[np.float64]:
        """Return ``1 - exp(-H0(t) exp(linear))``, one row per person, one column per horizon."""
        hazard = self.at(horizons)
        lin = np.asarray(linear, dtype=np.float64)
        if lin.ndim != 1:
            raise DataError(
                message(
                    "Linear predictors must be a one-dimensional array.",
                    f"Got shape {lin.shape}.",
                    "Pass one linear predictor per row.",
                    lin.shape,
                )
            )
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            log_hazard = np.log(hazard)
            exponent = np.exp(log_hazard[np.newaxis, :] + lin[:, np.newaxis])
            computed = -np.expm1(-exponent)
        risk: NDArray[np.float64] = np.where(
            (hazard[np.newaxis, :] == 0.0) & np.isfinite(lin[:, np.newaxis]),
            0.0,
            computed,
        )
        return risk

    def to_arrow(self) -> pa.Table:
        """Return the table of ``Model.baseline_hazard``: ``day`` and ``cumulative_hazard``."""
        import pyarrow as pa

        return pa.table(
            {
                "day": pa.array(self._days, type=pa.int32()),
                "cumulative_hazard": pa.array(self._cumulative, type=pa.float64()),
            }
        )

    @classmethod
    def from_arrow(cls, table: pa.Table) -> BaselineHazard:
        """Rebuild it from the table of `to_arrow`."""
        import pyarrow as pa

        missing = [c for c in ("day", "cumulative_hazard") if c not in table.column_names]
        if missing:
            raise DataError(
                message(
                    "The baseline hazard table is missing required columns.",
                    f"Missing column(s): {', '.join(missing)}.",
                    "Pass a baseline hazard table written by BaselineHazard.to_arrow.",
                    missing,
                )
            )
        day_col = table.column("day")
        hazard_col = table.column("cumulative_hazard")
        if day_col.null_count or hazard_col.null_count:
            raise DataError(
                message(
                    "The baseline hazard table contains missing values.",
                    "Every day and cumulative hazard value must be known.",
                    "Write a complete baseline hazard table with BaselineHazard.to_arrow.",
                    {"day": day_col.null_count, "cumulative_hazard": hazard_col.null_count},
                )
            )
        if not pa.types.is_integer(day_col.type):
            raise DataError(
                message(
                    "Baseline hazard days must be whole numbers.",
                    f"Found column type {day_col.type}.",
                    "Store integers in the 'day' column.",
                    str(day_col.type),
                )
            )
        if not (pa.types.is_floating(hazard_col.type) or pa.types.is_integer(hazard_col.type)):
            raise DataError(
                message(
                    "Baseline cumulative hazard values must be numbers.",
                    f"Found column type {hazard_col.type}.",
                    "Store finite numbers in the 'cumulative_hazard' column.",
                    str(hazard_col.type),
                )
            )
        days = np.asarray(day_col.to_numpy(), dtype=np.int64)
        cumulative = np.asarray(hazard_col.to_numpy(), dtype=np.float64)
        if (
            len(days) == 0
            or bool(np.any(days < 1))
            or bool(np.any(np.diff(days) <= 0))
            or not bool(np.all(np.isfinite(cumulative)))
            or bool(np.any(cumulative < 0.0))
            or bool(np.any(np.diff(cumulative) < 0.0))
        ):
            raise DataError(
                message(
                    "The baseline hazard table holds invalid days or cumulative hazard values.",
                    "Days must be strictly increasing integers from 1, and cumulative hazards "
                    "must be finite, non-negative, and non-decreasing.",
                    "Write a valid baseline hazard table with BaselineHazard.to_arrow.",
                    f"{len(days)} rows",
                )
            )
        return cls(days, cumulative)


def checked_horizons(horizons: Sequence[int] | None) -> list[int]:
    """Return the horizons as whole numbers, or raise if a survival risk was asked without."""
    if horizons is None:
        raise SpecError(
            message(
                "A survival model was asked for risks without horizons.",
                "A time-to-event model gives the risk by a number of days at risk; it has "
                "no single risk.",
                "Pass horizons, such as horizons=[365].",
                horizons,
            )
        )
    return [int(h) for h in horizons]


def linear_predictor(
    features: Features,
    covariate_ids: NDArray[np.int64],
    coefficients: NDArray[np.float64],
    *,
    require_all: bool,
) -> NDArray[np.float64]:
    """Return the weighted sum of each row's covariates.

    Args:
        features: The rows.
        covariate_ids: The covariates with a weight, sorted.
        coefficients: Their weights.
        require_all: Raise when the features lack a weighted covariate (a fitted model,
            whose preprocessing makes every covariate); otherwise it counts as zero (a
            model from published coefficients, where a database may lack one).

    Raises:
        DataError: If ``require_all`` and the features lack a weighted covariate.
    """
    ids = np.asarray(features.reference.column("covariate_id").to_numpy(), dtype=np.int64)
    weights = np.zeros(len(ids), dtype=np.float64)
    if len(covariate_ids):
        order = np.argsort(ids, kind="stable")
        position = np.clip(np.searchsorted(ids[order], covariate_ids), 0, max(len(ids) - 1, 0))
        found = (
            ids[order][position] == covariate_ids
            if len(ids)
            else np.zeros(len(covariate_ids), dtype=np.bool_)
        )
        if require_all and not found.all():
            raise DataError(
                message(
                    "The features lack covariates that the model uses.",
                    "The model's preprocessing should have produced them, so the features "
                    "were not made by this model's preprocessing.",
                    "Predict with prognos.predict, which replays the model's preprocessing.",
                    covariate_ids[~found][:5].tolist(),
                )
            )
        weights[order[position[found]]] = coefficients[found]
    return csr_matvec(features.to_csr(), weights)


class CoxFitted(FittedEstimator):
    """A fitted Cox model: one coefficient per covariate and a cumulative baseline hazard."""

    def __init__(
        self,
        *,
        covariate_ids: NDArray[np.int64],
        coefficients: NDArray[np.float64],
        baseline: BaselineHazard,
    ) -> None:
        coefficients = np.asarray(coefficients, dtype=np.float64)
        covariate_ids = np.asarray(covariate_ids, dtype=np.int64)
        keep = coefficients != 0
        order = np.argsort(covariate_ids[keep], kind="stable")
        self._covariate_ids = covariate_ids[keep][order]
        self._coefficients = coefficients[keep][order]
        self._covariate_ids.flags.writeable = False
        self._coefficients.flags.writeable = False
        self._baseline = baseline

    def linear_weights(self) -> LinearWeights:
        """Return the active log-hazard coefficients for zero-copy fast scoring."""
        return LinearWeights(
            intercept=None,
            covariate_ids=self._covariate_ids,
            coefficients=self._coefficients,
        )

    @property
    def baseline(self) -> BaselineHazard:
        """The cumulative baseline hazard."""
        return self._baseline

    @property
    def baseline_hazard(self) -> pa.Table:
        """The cumulative baseline hazard as a table of ``day`` and ``cumulative_hazard``."""
        return self._baseline.to_arrow()

    def linear_predictor(self, features: Features) -> NDArray[np.float64]:
        """Return the weighted sum of covariates (the log relative hazard) of each row."""
        return linear_predictor(features, self._covariate_ids, self._coefficients, require_all=True)

    def predict_risk(
        self, features: Features, *, horizons: Sequence[int] | None = None
    ) -> NDArray[np.float64]:
        """Return the probability of the outcome by each horizon, one column per horizon.

        Args:
            features: The rows, preprocessed as at fit.
            horizons: Days at risk, the first day at risk being day 1.

        Raises:
            SpecError: If no horizons are given.
            DataError: If a horizon is beyond the follow-up the baseline hazard covers.
        """
        asked = checked_horizons(horizons)
        return self._baseline.risk(self.linear_predictor(features), asked)

    def importance(self) -> Mapping[int, float]:
        """Return the non-zero coefficients (log hazard ratios) by ``covariate_id``."""
        return dict(zip(self._covariate_ids.tolist(), self._coefficients.tolist(), strict=True))

    def save(self, directory: str | os.PathLike[str]) -> None:
        """Write the coefficients and the baseline hazard as Parquet, with a JSON header."""
        import pyarrow as pa

        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        (target / "estimator.json").write_text(json.dumps({"format": _FORMAT}, indent=2))
        write_parquet(
            pa.table(
                {
                    "covariate_id": pa.array(self._covariate_ids, type=pa.int64()),
                    "coefficient": pa.array(self._coefficients, type=pa.float64()),
                }
            ),
            target / "coefficients.parquet",
        )
        write_parquet(self._baseline.to_arrow(), target / "baseline_hazard.parquet")


def load_cox(directory: str | os.PathLike[str]) -> CoxFitted:
    """Read a Cox model written by `CoxFitted.save`.

    Raises:
        DataError: If the directory does not hold a saved Cox model.
    """
    import pyarrow as pa

    source = Path(directory)
    try:
        header = json.loads((source / "estimator.json").read_text())
    except (OSError, ValueError) as error:
        raise DataError(
            message(
                "The directory does not hold a saved Cox model.",
                f"Reading it failed: {error}.",
                "Pass the estimator directory of a model written by Model.save.",
                str(source),
            )
        ) from error
    check_format(header, kind="cox", version=_FORMAT_VERSION, path=source, field="format")
    try:
        table = read_parquet(source / "coefficients.parquet")
        baseline = read_parquet(source / "baseline_hazard.parquet")
        id_col = table.column("covariate_id")
        coef_col = table.column("coefficient")
        if id_col.null_count or coef_col.null_count:
            raise ValueError("coefficients table contains missing values")
        if not pa.types.is_integer(id_col.type):
            raise TypeError("covariate_id column must contain integers")
        if not (pa.types.is_floating(coef_col.type) or pa.types.is_integer(coef_col.type)):
            raise TypeError("coefficient column must contain numbers")
        covariate_ids = np.asarray(id_col.to_numpy(), dtype=np.int64)
        coefficients = np.asarray(coef_col.to_numpy(), dtype=np.float64)
        if not np.all(np.isfinite(coefficients)):
            raise ValueError("coefficients must be finite")
        return CoxFitted(
            covariate_ids=covariate_ids,
            coefficients=coefficients,
            baseline=BaselineHazard.from_arrow(baseline),
        )
    except (OSError, KeyError, TypeError, ValueError, DataError, pa.ArrowInvalid) as error:
        raise DataError(
            message(
                "The directory does not hold a saved Cox model.",
                f"Reading it failed: {error}.",
                "Pass the estimator directory of a model written by Model.save.",
                str(source),
            )
        ) from error


def partial_log_likelihood(
    score: NDArray[np.float64], outcome: NDArray[np.bool_], days: NDArray[np.int64]
) -> float:
    """Return the Cox partial log-likelihood of rows under a log relative hazard, Breslow ties.

    The sum over outcomes of ``score_i - log(sum of exp(score_j) over j at risk on the
    day of i)``, the people at risk being those with days at risk at least that day.
    It does not change when a constant is added to every score.
    """
    score = np.asarray(score, dtype=np.float64)
    days = np.asarray(days, dtype=np.int64)
    outcome = np.asarray(outcome, dtype=np.bool_)
    if not outcome.any():
        return 0.0
    if _can_use_day_bincount(days, score):
        _, mid, at_risk_sum = _day_at_risk_sums(days, score)
        ev_days = days[outcome]
        return float(np.sum(score[outcome] - (mid + np.log(at_risk_sum[ev_days]))))
    sorted_days, log_at_risk = _log_risk_set(days, score)
    first = np.searchsorted(sorted_days, days[outcome], side="left")
    return float(np.sum(score[outcome] - log_at_risk[first]))
