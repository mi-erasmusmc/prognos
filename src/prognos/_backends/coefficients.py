"""Models from published coefficients or points: a weighted sum turned into a risk.

Nothing is fitted. The fitted state is the intercept, one weight per covariate, the link
and, for a points score, the table from total score to risk. It is saved as JSON and
Parquet, so a saved model needs only NumPy to predict and holds no code.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np

from prognos._backends.survival import BaselineHazard, checked_horizons, linear_predictor
from prognos._engine.parquet import read_parquet, write_parquet
from prognos._errors import DataError, check_format, message
from prognos.extend import Features, FittedEstimator

if TYPE_CHECKING:
    import pyarrow as pa
    from numpy.typing import NDArray

__all__ = ["CoefficientsFitted", "Link", "load_coefficients", "step_risk"]

Link = Literal["logistic", "identity", "points", "cox"]
"""How the weighted sum becomes a risk. ``"points"`` looks the total up in a table;
``"cox"`` combines it with a cumulative baseline hazard into a risk by each horizon."""

_FORMAT_VERSION = (1, 0)
_FORMAT = "prognos.coefficients/{}.{}".format(*_FORMAT_VERSION)
_WHOLE = 1e-9
"""A total score this close to a whole number is that number before the table lookup."""


def step_risk(
    score: NDArray[np.float64], table: Sequence[tuple[float, float]]
) -> NDArray[np.float64]:
    """Return the risk of each total score from a step function.

    ``table`` holds (score, risk) pairs sorted by score. A score within ``1e-9`` of a
    whole number is first taken as that number, because a sum of fractional points
    that should be whole is often a little off in floating point (0.7 + 0.2 + 0.1 is
    0.9999999999999999). A score then takes the risk of the largest key at or below
    it; a score below the lowest key takes the lowest key's risk, and one above the
    highest key takes the highest key's.
    """
    keys = np.asarray([key for key, _ in table], dtype=np.float64)
    risks = np.asarray([risk for _, risk in table], dtype=np.float64)
    total = np.asarray(score, dtype=np.float64)
    whole = np.round(total)
    total = np.where(np.abs(total - whole) <= _WHOLE, whole, total)
    position = np.searchsorted(keys, total, side="right") - 1
    result: NDArray[np.float64] = risks[np.clip(position, 0, len(keys) - 1)]
    return result


class CoefficientsFitted(FittedEstimator):
    """The fitted state of a model built by ``Model.from_coefficients``."""

    def __init__(
        self,
        *,
        link: Link,
        intercept: float,
        covariate_ids: NDArray[np.int64],
        coefficients: NDArray[np.float64],
        risk_by_score: Sequence[tuple[float, float]] | None = None,
        baseline: BaselineHazard | None = None,
    ) -> None:
        order = np.argsort(covariate_ids, kind="stable")
        self._link: Link = link
        self._intercept = float(intercept)
        self._covariate_ids = np.asarray(covariate_ids, dtype=np.int64)[order]
        self._coefficients = np.asarray(coefficients, dtype=np.float64)[order]
        self._covariate_ids.flags.writeable = False
        self._coefficients.flags.writeable = False
        self._risk_by_score = (
            None
            if risk_by_score is None
            else tuple(sorted((float(k), float(v)) for k, v in risk_by_score))
        )
        self._baseline = baseline

    @property
    def baseline(self) -> BaselineHazard | None:
        """The fitted cumulative baseline hazard wrapper, or ``None`` for other links."""
        return self._baseline

    @property
    def baseline_hazard(self) -> pa.Table | None:
        """The cumulative baseline hazard of the Cox link: ``day`` and ``cumulative_hazard``.

        ``None`` for the other links.
        """
        return None if self._baseline is None else self._baseline.to_arrow()

    @property
    def link(self) -> Link:
        """How the weighted sum becomes a risk."""
        return self._link

    @property
    def intercept(self) -> float | None:
        """The intercept of a logistic model, on the logit scale; ``None`` for other links.

        ``Model.intercept`` promises the logit scale, which only the logistic link has.
        The intercept of the other links is in `offset`.
        """
        return self._intercept if self._link == "logistic" else None

    @property
    def offset(self) -> float:
        """The intercept as given, on the scale of the weighted sum, whatever the link."""
        return self._intercept

    @property
    def risk_by_score(self) -> tuple[tuple[float, float], ...] | None:
        """The (total score, risk) table of a points score, sorted by score."""
        return self._risk_by_score

    def linear_predictor(self, features: Features) -> NDArray[np.float64]:
        """Return the intercept plus the weighted sum of the covariates, for each row.

        A covariate of the model that the features lack counts as zero: a database
        without it has nobody with it.
        """
        linear = linear_predictor(
            features, self._covariate_ids, self._coefficients, require_all=False
        )
        return np.asarray(self._intercept + linear, dtype=np.float64)

    def predict_risk(
        self, features: Features, *, horizons: Sequence[int] | None = None
    ) -> NDArray[np.float64]:
        """Return the risk of the outcome in the time-at-risk for each row.

        For the Cox link, the risk by each horizon instead: one column per horizon,
        ``1 - exp(-H0(t) exp(intercept + weighted sum))``.

        Raises:
            DataError: If the link is ``"identity"`` and a weighted sum is outside 0 to 1,
                or, for the Cox link, a horizon is beyond the last day of the baseline
                hazard.
            SpecError: For the Cox link, if no horizons are given.
        """
        linear = self.linear_predictor(features)
        if self._link == "cox":
            assert self._baseline is not None
            return self._baseline.risk(linear, checked_horizons(horizons))
        if self._link == "logistic":
            risk: NDArray[np.float64] = 1.0 / (1.0 + np.exp(-linear))
            return risk
        if self._link == "points":
            assert self._risk_by_score is not None
            return step_risk(linear, self._risk_by_score)
        outside = ~((linear >= 0.0) & (linear <= 1.0))
        if bool(outside.any()):
            raise DataError(
                message(
                    "A model with the identity link gave risks outside 0 to 1.",
                    "With link='identity' the weighted sum is the risk, so the "
                    "coefficients must keep it between 0 and 1 for every person.",
                    "Check the coefficients and the intercept, or use link='logistic'.",
                    f"{int(outside.sum())} rows, for example {float(linear[outside][0])!r}",
                )
            )
        return linear

    def importance(self) -> Mapping[int, float]:
        """Return the non-zero coefficients (or points) by ``covariate_id``."""
        keep = self._coefficients != 0
        return dict(
            zip(
                self._covariate_ids[keep].tolist(),
                self._coefficients[keep].tolist(),
                strict=True,
            )
        )

    def save(self, directory: str | os.PathLike[str]) -> None:
        """Write the link, the intercept and the score table as JSON, the weights as Parquet."""
        import pyarrow as pa

        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        table = None if self._risk_by_score is None else [list(row) for row in self._risk_by_score]
        (target / "estimator.json").write_text(
            json.dumps(
                {
                    "format": _FORMAT,
                    "link": self._link,
                    "intercept": self._intercept,
                    "risk_by_score": table,
                },
                indent=2,
            )
        )
        write_parquet(
            pa.table(
                {
                    "covariate_id": pa.array(self._covariate_ids, type=pa.int64()),
                    "coefficient": pa.array(self._coefficients, type=pa.float64()),
                }
            ),
            target / "coefficients.parquet",
        )
        if self._baseline is not None:
            write_parquet(self._baseline.to_arrow(), target / "baseline_hazard.parquet")


def load_coefficients(directory: str | os.PathLike[str]) -> CoefficientsFitted:
    """Read a model written by `CoefficientsFitted.save`.

    Raises:
        DataError: If the directory does not hold such a model.
    """
    import pyarrow as pa

    source = Path(directory)
    try:
        header = json.loads((source / "estimator.json").read_text())
    except (OSError, ValueError) as error:
        raise DataError(
            message(
                "The directory does not hold a model built from coefficients.",
                f"Reading it failed: {error}.",
                "Pass the estimator directory of a model written by Model.save.",
                str(source),
            )
        ) from error
    check_format(header, kind="coefficients", version=_FORMAT_VERSION, path=source, field="format")
    try:
        table = read_parquet(source / "coefficients.parquet")
        intercept = float(header["intercept"])
        if not np.isfinite(intercept):
            raise ValueError("intercept must be finite")
        link = header.get("link")
        rows = header.get("risk_by_score")
        if link not in ("logistic", "identity", "points", "cox") or (link == "points") != (
            rows is not None
        ):
            raise ValueError(f"invalid link or risk_by_score: link={link!r}")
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
        score_table = (
            None if rows is None else [(float(score), float(risk)) for score, risk in rows]
        )
        baseline = None
        if link == "cox":
            baseline = BaselineHazard.from_arrow(read_parquet(source / "baseline_hazard.parquet"))
        return CoefficientsFitted(
            link=link,
            intercept=intercept,
            covariate_ids=covariate_ids,
            coefficients=coefficients,
            risk_by_score=score_table,
            baseline=baseline,
        )
    except (OSError, KeyError, TypeError, ValueError, DataError, pa.ArrowInvalid) as error:
        raise DataError(
            message(
                "The directory does not hold a model built from coefficients.",
                f"Reading it failed: {error}.",
                "Pass the estimator directory of a model written by Model.save.",
                str(source),
            )
        ) from error
