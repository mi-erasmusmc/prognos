"""Hyperparameter search: candidate values and how they are compared."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Generic, Literal, TypeVar

from prognos._errors import SpecError, message
from prognos._errors import check_choice as _check_choice
from prognos._errors import check_int as _check_int
from prognos._errors import check_sequence as _check_sequence
from prognos._errors import fail_field as _fail
from prognos._errors import is_number as _is_number

__all__ = ["Choice", "LogUniform", "Search", "Tuning", "Uniform"]

T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class Search(Generic[T]):
    """Base class of a hyperparameter given as candidates instead of one value."""


@dataclass(frozen=True, slots=True)
class Choice(Search[T]):
    """Try each of these values.

    Example:
        >>> import prognos as pg
        >>> pg.XGBoost(max_depth=pg.Choice([4, 6, 8]))  # doctest: +SKIP
    """

    values: Sequence[T]

    def __post_init__(self) -> None:
        values = _check_sequence(
            "Choice",
            "values",
            self.values,
            why="Each value in the list is tried.",
            fix="Pass a list or tuple, such as Choice([4, 6, 8]).",
        )
        if len(set(map(repr, values))) != len(values):
            _fail(
                "Choice",
                "values",
                "must not repeat a value",
                "A repeated value is fitted twice and wastes the search.",
                "Remove the duplicates.",
                values,
            )
        object.__setattr__(self, "values", values)


@dataclass(frozen=True, slots=True)
class Uniform(Search[float]):
    """Draw values evenly between ``low`` and ``high``."""

    low: float
    high: float

    def __post_init__(self) -> None:
        _check_range(self, positive=False)


@dataclass(frozen=True, slots=True)
class LogUniform(Search[float]):
    """Draw values between ``low`` and ``high``, evenly on a logarithmic scale."""

    low: float
    high: float

    def __post_init__(self) -> None:
        _check_range(self, positive=True)


@dataclass(frozen=True, slots=True, kw_only=True)
class Tuning:
    """How candidates are generated and compared.

    Every model is tuned the same way: on the folds of the partition, with preprocessing
    fitted inside each fold. A model with no `Search` values is not tuned.

    Args:
        strategy: ``"grid"`` tries every combination of the candidate values (ranges are
            cut into ``candidates`` points). ``"random"`` draws ``candidates``
            combinations, without replacement, and stops at the size of the grid.
            ``"auto"`` uses an adaptive unimodal search in log-variance for 1D
            ``LogUniform`` prior-variance tuning on Cyclops linear models, a grid when
            every search is a `Choice` or there is only one range, and random draws
            otherwise.
        candidates: Number of points per range for ``"grid"``, or number of draws for
            ``"random"``.
        metric: The metric to optimize on the held-out folds. ``"brier"``, ``"log_loss"``,
            and ``"integrated_brier"`` are minimized; the others are maximized. ``"auto"``
            uses the log-likelihood, which works for binary and survival models.

    The performance found during tuning is optimistic, because the same folds chose
    the hyperparameters. The test set gives the honest estimate.
    """

    strategy: Literal["auto", "grid", "random"] = "auto"
    candidates: int = 10
    metric: Literal[
        "auto",
        "auroc",
        "auprc",
        "brier",
        "log_loss",
        "c_index",
        "c_index_uno",
        "integrated_brier",
    ] = "auto"

    def __post_init__(self) -> None:
        _check_choice("Tuning", "strategy", self.strategy, ("auto", "grid", "random"))
        _check_int("Tuning", "candidates", self.candidates, minimum=1)
        _check_choice(
            "Tuning",
            "metric",
            self.metric,
            (
                "auto",
                "auroc",
                "auprc",
                "brier",
                "log_loss",
                "c_index",
                "c_index_uno",
                "integrated_brier",
            ),
        )


def _check_range(search: Uniform | LogUniform, *, positive: bool) -> None:
    """Check the bounds of a range and store them as floats."""
    owner = type(search).__name__
    for field_name in ("low", "high"):
        value = getattr(search, field_name)
        if not _is_number(value):
            _fail(
                owner,
                field_name,
                "must be a finite number",
                "It is a bound of the range to draw from.",
                "Pass a number.",
                value,
            )
        object.__setattr__(search, field_name, float(value))
    if positive and search.low <= 0:
        _fail(
            owner,
            "low",
            "must be above 0",
            "A logarithmic scale has no zero or negative values.",
            "Use a small positive lower bound, or Uniform.",
            search.low,
        )
    if search.high <= search.low:
        raise SpecError(
            message(
                f"{owner} has high {search.high} not above low {search.low}.",
                "A range needs a lower bound below its upper bound.",
                "Swap the bounds, or use Choice for a single value.",
                search,
            )
        )
