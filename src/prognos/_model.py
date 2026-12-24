"""Fitted models and predictions."""

from __future__ import annotations

import contextlib
import dataclasses
import html
import json
import logging
import math
import os
import threading
import time
import warnings
from collections.abc import Generator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast, overload

import numpy as np

from prognos import _persistence
from prognos._codec import spec_hash as codec_hash
from prognos._coefficients import (
    CoefficientKey,
    coefficients_link,
    is_from_coefficients,
    no_development,
    resolve_coefficients,
    resolve_defaults,
    score_table,
)
from prognos._data import Attrition, CovariateData, PredictionData, _check_windows
from prognos._database import CdmDatabase, DataSource
from prognos._engine.cache import spec_hash as key_hash
from prognos._errors import (
    DataError,
    SpecError,
    expect,
    expect_count,
    expect_path,
    is_int,
    is_number,
    message,
)
from prognos._export import model_outcomes_withheld, safe_count
from prognos._fitting import (
    Candidate,
    ParquetPreloadResult,
    Scorer,
    SurvivalScorer,
    apply_steps,
    auto_search_variance,
    can_stream_steps_to_cyclops,
    candidates,
    compute_multifold_parquet_stats,
    cross_validate,
    fit_preloaded,
    fit_steps,
    log_likelihood,
    preload_cyclops_from_parquet,
    preload_cyclops_training,
    release_allocator_memory,
    stream_linear_predictor_from_parquet,
    survival_log_likelihood,
)
from prognos._metrics import BINARY_METRICS, BinaryKernel, SurvivalKernel, adjusted_risk
from prognos._persistence import Adjustment
from prognos._problem import Cohort, Problem, check_survival_follow_up
from prognos._progress import progress_scope, safe_log_count, safe_outcome_count
from prognos._provenance import Provenance, capture_provenance
from prognos._seeds import derive_seed
from prognos._split import Partition
from prognos._tuning import LogUniform, Tuning
from prognos.covariates import Covariates
from prognos.extend import (
    Estimator,
    Features,
    FittedEstimator,
    FittedStep,
    OutcomeType,
    TrainingData,
)
from prognos.preprocessing import PreprocessingStep

if TYPE_CHECKING:
    import pyarrow as pa
    from numpy.typing import NDArray
    from scipy.sparse import sparray, spmatrix

    from prognos._prepared import PreparedSplit, PreparedTestSet

__all__ = ["DevelopmentSummary", "Label", "Model", "Predictions", "fit", "predict"]

Label = Literal["train", "cv", "test", "validation", "recalibrated", "new"]
"""Which rows a set of predictions or an evaluation is for."""


@dataclass(frozen=True, slots=True, kw_only=True)
class DevelopmentSummary:
    """Aggregates from the data a model was developed on. Travels with the model.

    When the model is saved, counts below the minimum cell count are suppressed, and so
    are the means of rare covariates.

    Attributes:
        source: The development database.
        attrition: How the development population shrank from the target cohort.
        n: Cohort entries in the development population.
        n_outcomes: Entries with the outcome. ``None`` if it was suppressed when the
            model was saved.
        performance: The metrics on the development test set, as in
            ``Evaluation.metrics``, or ``None`` if there was no test set (for example a
            model built with `Model.from_coefficients`).
        covariate_summary: Each covariate's mean and standard deviation in the
            development population, by outcome, as in
            ``PredictionData.covariate_summary``.
        test_n: Entries in the test set that ``performance`` was measured on, or
            ``None`` if not known.
        test_n_outcomes: Of them, entries with the outcome, or ``None`` if not known.
            `Model.save` writes ``performance`` with a minimum cell count above 1
            only when it knows these and they, and the rest of the population beside
            them, are allowed: the metrics give the test set's outcome rate back.
    """

    source: DataSource | None
    attrition: Attrition
    n: int
    n_outcomes: int | None
    performance: pa.Table | None
    covariate_summary: pa.Table
    test_n: int | None = None
    test_n_outcomes: int | None = None
    _test_horizon_counts: Mapping[int, tuple[int, int, int]] | None = dataclasses.field(
        default=None, repr=False, compare=False
    )
    _exported_minimum: int | None = dataclasses.field(default=None, repr=False, compare=False)

    def __repr__(self) -> str:
        source_name = self.source.name if self.source is not None else None
        return (
            f"DevelopmentSummary(source={source_name!r}, n={safe_count(self.n)!r}, "
            f"covariates={self.covariate_summary.num_rows}, "
            f"has_performance={self.performance is not None})"
        )


class Predictions:
    """Predicted risks for a set of cohort entries, with their observed outcomes.

    Patient-level data: it can be evaluated and inspected locally, and cannot be exported.
    """

    __slots__ = ("_attrition", "_grid", "_horizons", "_label", "_outcome_type", "_table")

    _table: pa.Table
    _outcome_type: OutcomeType
    _horizons: tuple[int, ...]
    _label: Label
    _attrition: Attrition | None
    _grid: tuple[int, ...]

    @classmethod
    def _create(
        cls,
        table: pa.Table,
        *,
        outcome_type: OutcomeType,
        horizons: Sequence[int],
        label: Label,
        attrition: Attrition | None = None,
        grid: Sequence[int] = (),
    ) -> Predictions:
        """Build predictions from a table with the columns of `to_arrow`.

        Args:
            table: One row per cohort entry.
            outcome_type: ``"binary"`` or ``"survival"``.
            horizons: The horizons in days at risk; one for a binary model.
            label: Which rows these are.
            attrition: How the people were selected, for predictions from a database.
            grid: For survival predictions, the days at risk of the fixed grid that the
                integrated Brier score uses: increasing days, the last at most the last
                horizon. The table then has a column ``risk_grid_<day>`` for each, the
                risk by that day. Empty when the predictions carry no grid; the
                integrated Brier score is then missing with a reason.

        Returns:
            The predictions.

        Raises:
            DataError: If a column is missing, a risk is missing or outside 0 to 1, an
                outcome is missing for rows whose outcomes are known, or the horizons do
                not fit the outcome type.
        """
        import numpy as np
        import pyarrow as pa

        from prognos._errors import DataError, message

        if outcome_type not in ("binary", "survival"):
            raise DataError(
                message(
                    "Predictions have an unknown outcome type.",
                    "Only binary and survival predictions can be evaluated.",
                    "Pass outcome_type='binary' or 'survival'.",
                    outcome_type,
                )
            )
        if label not in ("train", "cv", "test", "validation", "recalibrated", "new"):
            raise DataError(
                message(
                    "Predictions have an unknown label.",
                    "The label says which rows the predictions are for.",
                    "Use one of train, cv, test, validation, recalibrated or new.",
                    label,
                )
            )
        hs = tuple(int(h) for h in horizons)
        if (
            not hs
            or any(h < 1 for h in hs)
            or list(hs) != sorted(set(hs))
            or (outcome_type == "binary" and len(hs) != 1)
        ):
            raise DataError(
                message(
                    "The horizons of the predictions are invalid.",
                    "Horizons are increasing whole days at risk, counted from day 1, and a "
                    "binary model has exactly one, the length of the time-at-risk.",
                    "Pass increasing positive horizons, one for a binary model.",
                    hs,
                )
            )
        days = tuple(int(day) for day in grid)
        if days and (
            outcome_type != "survival"
            or any(day < 1 for day in days)
            or list(days) != sorted(set(days))
            or days[-1] > hs[-1]
        ):
            raise DataError(
                message(
                    "The grid of the predictions is invalid.",
                    "The grid is for survival predictions: increasing whole days at risk, "
                    "none beyond the last horizon.",
                    "Pass increasing positive days up to the last horizon, or no grid.",
                    days,
                )
            )
        risk_columns = ["risk"] if outcome_type == "binary" else [f"risk_{h}" for h in hs]
        risk_columns += [f"risk_grid_{day}" for day in days]
        required = [
            "row_id",
            "person_id",
            "index_date",
            "outcome",
            "days_at_risk",
            "age",
            "sex",
            *risk_columns,
        ]
        missing = [c for c in required if c not in table.column_names]
        if missing:
            raise DataError(
                message(
                    "The predictions table lacks required columns.",
                    "Evaluation needs the risk, the outcome and the person of every row.",
                    f"Add the columns; the full list is {required}.",
                    missing,
                )
            )
        for name in ("row_id", "person_id"):
            if table[name].null_count:
                raise DataError(
                    message(
                        f"The predictions column {name} has missing values.",
                        "Every row must identify its cohort entry and its person.",
                        f"Fill {name} for every row.",
                        f"{table[name].null_count} missing",
                    )
                )
        for name in risk_columns:
            column = table[name]
            if not pa.types.is_floating(column.type):
                column = column.cast(pa.float64())
                table = table.set_column(table.schema.get_field_index(name), name, column)
            values = column.to_numpy(zero_copy_only=False).astype(np.float64)
            bad = int(column.null_count) + int(
                np.count_nonzero(~((values >= 0.0) & (values <= 1.0)))
            )
            if bad:
                raise DataError(
                    message(
                        f"The predictions column {name} has risks outside 0 to 1.",
                        "A risk is a probability; a missing or out-of-range risk cannot "
                        "be evaluated.",
                        "Pass probabilities, not linear predictors or survival probabilities.",
                        f"{bad} invalid risks",
                    )
                )
        has_outcomes = label != "new"
        if has_outcomes:
            outcome = table["outcome"]
            missing_count = outcome.null_count + table["days_at_risk"].null_count
            if missing_count:
                raise DataError(
                    message(
                        "The predictions have missing outcomes or days at risk.",
                        f"Rows labelled {label!r} must have known outcomes to be evaluated.",
                        "Fill outcome and days_at_risk, or label the predictions 'new'.",
                        f"{missing_count} missing",
                    )
                )
            if not pa.types.is_boolean(outcome.type):
                codes = outcome.to_numpy(zero_copy_only=False)
                if not bool(np.isin(codes, (0, 1)).all()):
                    raise DataError(
                        message(
                            "The predictions column outcome is not 0 or 1.",
                            "The outcome says whether the outcome occurred.",
                            "Pass a boolean column, or integers 0 and 1.",
                            str(outcome.type),
                        )
                    )
                table = table.set_column(
                    table.schema.get_field_index("outcome"),
                    "outcome",
                    pa.array(codes != 0, type=pa.bool_()),
                )
        self = object.__new__(cls)
        self._table = table
        self._outcome_type = outcome_type
        self._horizons = hs
        self._label = label
        self._attrition = attrition
        self._grid = days
        return self

    @classmethod
    def concat(
        cls,
        predictions: Sequence[Predictions],
        *,
        label: Label | None = None,
    ) -> Predictions:
        """Pool predictions from disjoint row subsets (such as nested CV outer folds).

        All inputs must share the same ``outcome_type``, ``horizons``, survival grid, and
        ``has_outcomes`` flag, and have disjoint ``row_id`` values.

        Args:
            predictions: Non-empty sequence of `Predictions` to concatenate.
            label: Optional label for the combined predictions. Defaults to the first
                item's label (e.g. ``"test"``).

        Returns:
            Combined `Predictions` ready for `evaluate`.

        Raises:
            SpecError: If ``predictions`` is empty or contains non-`Predictions` items.
            DataError: If items disagree on outcome type, horizons, or grid, or share
                overlapping ``row_id`` values.
        """
        import numpy as np
        import pyarrow as pa

        from prognos._errors import DataError, SpecError, message

        if isinstance(predictions, (str, bytes)) or not isinstance(predictions, Sequence):
            raise SpecError(
                message(
                    "predictions must be a non-empty sequence of Predictions.",
                    "Predictions.concat pools predictions from disjoint subsets such as "
                    "nested CV outer folds.",
                    "Pass a list or tuple of Predictions objects.",
                    type(predictions).__name__,
                )
            )
        items = tuple(predictions)
        if not items or any(not isinstance(p, Predictions) for p in items):
            raise SpecError(
                message(
                    "predictions must be a non-empty sequence of Predictions.",
                    "Every item passed to Predictions.concat must be a Predictions object.",
                    "Pass at least one Predictions instance.",
                    [type(p).__name__ for p in items] if items else items,
                )
            )
        first = items[0]
        target_label = first._label if label is None else label
        for idx, item in enumerate(items[1:], start=1):
            if item._outcome_type != first._outcome_type:
                raise DataError(
                    message(
                        "Cannot concatenate binary and survival Predictions.",
                        f"Item 0 has outcome_type={first._outcome_type!r}, but item {idx} has "
                        f"{item._outcome_type!r}.",
                        "Concatenate predictions of the same outcome type only.",
                        (first._outcome_type, item._outcome_type),
                    )
                )
            if item._horizons != first._horizons:
                raise DataError(
                    message(
                        "Cannot concatenate Predictions with different horizons.",
                        f"Item 0 has horizons={first._horizons}, but item {idx} has "
                        f"{item._horizons}.",
                        "Predict at identical horizons before concatenating.",
                        (first._horizons, item._horizons),
                    )
                )
            if item._grid != first._grid:
                raise DataError(
                    message(
                        "Cannot concatenate survival Predictions with different grids.",
                        "Integrated Brier score grids must match across concatenated slices.",
                        "Ensure every slice was predicted with the same horizon grid.",
                        (first._grid, item._grid),
                    )
                )
            if item.has_outcomes != first.has_outcomes:
                raise DataError(
                    message(
                        "Cannot concatenate labeled and unlabeled ('new') Predictions.",
                        "All concatenated predictions must either have outcomes or all be 'new'.",
                        "Pool only predictions with outcomes, or only 'new' predictions.",
                        (first._label, item._label),
                    )
                )
        if target_label == "new" and first.has_outcomes:
            raise SpecError(
                message(
                    "Cannot relabel predictions with outcomes as 'new'.",
                    "Label 'new' is reserved for unlabeled prospective predictions.",
                    "Omit label= or pass e.g. label='test' or label='cv'.",
                    target_label,
                )
            )
        if target_label != "new" and not first.has_outcomes:
            raise SpecError(
                message(
                    "Cannot relabel 'new' predictions without outcomes as labeled.",
                    "Labeled predictions require observed outcomes and days_at_risk.",
                    "Omit label= or pass label='new'.",
                    target_label,
                )
            )
        common_cols = [
            col
            for col in first._table.column_names
            if all(col in p._table.column_names for p in items)
        ]
        tables = [p._table.select(common_cols) for p in items]
        combined = pa.concat_tables(tables)
        row_ids = np.asarray(combined.column("row_id").to_numpy(zero_copy_only=False), np.int64)
        if not _all_unique_int(row_ids):
            raise DataError(
                message(
                    "Cannot concatenate Predictions with overlapping row_id values.",
                    "Pooling overlapping splits would double-count entries and invalidate "
                    "evaluation metrics.",
                    "Pass predictions from disjoint row subsets (such as Partition.nested_cv).",
                    f"{row_ids.size - np.unique(row_ids).size} duplicate row_id(s)",
                )
            )
        return cls._create(
            combined,
            outcome_type=first._outcome_type,
            horizons=first._horizons,
            label=target_label,
            grid=first._grid,
        )

    @property
    def outcome_type(self) -> OutcomeType:
        """Whether the risks are for a binary or a time-to-event outcome."""
        return self._outcome_type

    @property
    def horizons(self) -> Sequence[int]:
        """The horizons at which risks are given, in days at risk.

        Horizon ``h`` means "by the end of the ``h``-th day at risk", the first day at
        risk counting as 1. Valid horizons run from 1 to the length of the time-at-risk.
        Binary models have one horizon, the length of the time-at-risk. Survival
        predictions also carry risks on a fixed grid of 20 evenly spaced days at risk,
        which the integrated Brier score uses; the grid is not listed here.
        """
        return self._horizons

    @property
    def label(self) -> Label:
        """Which rows these are. ``"new"`` means people whose outcome is not known."""
        return self._label

    @property
    def has_outcomes(self) -> bool:
        """False for predictions made for new people, which cannot be evaluated."""
        return self._label != "new"

    @property
    def attrition(self) -> Attrition | None:
        """How the people predicted for were selected from the target cohort.

        Present for predictions made from a database; ``None`` for predictions made
        from extracted data, whose attrition is on the data.
        """
        return self._attrition

    @property
    def risk(self) -> NDArray[np.float64]:
        """Predicted probabilities as a read-only NumPy float64 array.

        For binary models this is a 1D array of shape ``(n,)`` matching the ``risk``
        column. For survival models this is a 2D array of shape ``(n, len(horizons))``
        with one column per horizon in `horizons`.
        """
        if self._outcome_type == "binary":
            arr = np.asarray(
                self._table.column("risk").to_numpy(zero_copy_only=False), dtype=np.float64
            )
            if arr.flags.writeable:
                arr = arr.copy()
                arr.flags.writeable = False
            return arr
        cols = [
            np.asarray(
                self._table.column(f"risk_{h}").to_numpy(zero_copy_only=False), dtype=np.float64
            )
            for h in self._horizons
        ]
        out = (
            np.column_stack(cols) if cols else np.empty((self._table.num_rows, 0), dtype=np.float64)
        )
        out.flags.writeable = False
        return out

    def to_arrow(self) -> pa.Table:
        """Return one row per cohort entry.

        Columns: ``row_id``, ``person_id``, ``index_date``, ``outcome``, ``days_at_risk``,
        ``age``, ``sex``, and optional ``race`` and ``ethnicity`` when present in the
        population, followed by the risks: ``risk`` for a binary model, or one column
        ``risk_<horizon>`` per horizon (for example ``risk_365``) for a survival model.
        ``outcome`` and ``days_at_risk`` are null when `has_outcomes` is false.
        """
        return self._table

    def __len__(self) -> int:
        """Return the number of cohort entries predicted for."""
        return int(self._table.num_rows)

    @property
    def n(self) -> int:
        """The number of cohort entries predicted for."""
        return int(self._table.num_rows)

    def __arrow_c_stream__(self, requested_schema: object = None) -> object:
        """Export the predictions table via the Arrow C Stream PyCapsule interface."""
        return self._table.__arrow_c_stream__(cast("Any", requested_schema))

    def __repr__(self) -> str:
        return (
            f"Predictions(label={self._label!r}, outcome_type={self._outcome_type!r}, "
            f"n={self._table.num_rows}, horizons={list(self._horizons)})"
        )

    def _summary_items(self) -> list[tuple[str, str]]:
        import pyarrow.compute as pc

        n = self._table.num_rows
        items: list[tuple[str, str]] = [
            ("Label", self._label),
            ("Outcome type", self._outcome_type),
            ("Entries", safe_log_count(n)),
        ]
        if self.has_outcomes:
            n_out = int(pc.sum(self._table.column("outcome")).as_py() or 0)
            items.append(("Outcomes", safe_outcome_count(n, n_out)))
        else:
            items.append(("Outcomes", "not observed"))
        if self._outcome_type == "survival":
            items.append(("Horizons", ", ".join(f"{h}d" for h in self._horizons)))
        if n >= 5:
            risk = self.risk
            col = risk if risk.ndim == 1 else risk[:, -1]
            finite = col[np.isfinite(col)]
            if finite.size:
                label = (
                    "Risk range"
                    if self._outcome_type == "binary"
                    else f"Risk range (day {self._horizons[-1]})"
                )
                items.append((label, f"{float(finite.min()):.4f} to {float(finite.max()):.4f}"))
        return items

    def __str__(self) -> str:
        """Return a concise plain-text summary of the predictions."""
        return "\n".join(f"{key}: {value}" for key, value in self._summary_items())

    def _repr_html_(self) -> str:
        rows = "".join(
            f"<tr><th style='text-align:left'>{html.escape(key)}</th>"
            f"<td>{html.escape(value)}</td></tr>"
            for key, value in self._summary_items()
        )
        return f"<table>{rows}</table>"


_IMPORTANCE_UNSET: Any = object()


class Model:
    """A fitted model with everything needed to apply it elsewhere.

    It holds the problem, the covariates, the preprocessing with its fitted state, the
    fitted estimator and a summary of the development data. It holds no patient-level
    data. Use ``save(path, min_cell_count=...)`` to write a copy whose development
    counts are suppressed before sharing it.

    Example:
        >>> import prognos as pg
        >>> model = pg.Model.load("gi_bleed_model")  # doctest: +SKIP
        >>> model.importance  # doctest: +SKIP
    """

    __slots__ = (
        "_adjustment",
        "_covariates",
        "_cv_predictions",
        "_development",
        "_estimator",
        "_feature_reference",
        "_fitted_estimator",
        "_fitted_steps",
        "_horizons",
        "_importance_cache",
        "_input_reference",
        "_preprocessing",
        "_problem",
        "_provenance",
        "_tuning",
    )

    _problem: Problem
    _covariates: Covariates
    _estimator: Estimator
    _preprocessing: tuple[PreprocessingStep, ...]
    _fitted_steps: tuple[FittedStep, ...]
    _fitted_estimator: FittedEstimator
    _input_reference: pa.Table
    _horizons: tuple[int, ...]
    _tuning: pa.Table | None
    _cv_predictions: Predictions | None
    _development: DevelopmentSummary
    _provenance: Provenance
    _feature_reference: pa.Table
    _adjustment: Adjustment | None
    _importance_cache: Any

    @classmethod
    def _create(
        cls,
        *,
        problem: Problem,
        covariates: Covariates,
        estimator: Estimator,
        preprocessing: Sequence[PreprocessingStep],
        fitted_steps: Sequence[FittedStep],
        fitted_estimator: FittedEstimator,
        input_reference: pa.Table,
        horizons: Sequence[int],
        tuning: pa.Table | None,
        cv_predictions: Predictions | None,
        development: DevelopmentSummary,
        provenance: Provenance,
        adjustment: Adjustment | None = None,
    ) -> Model:
        """Build a model from its parts. Used by `fit`, `load` and ``_replace``.

        ``input_reference`` is the covariate reference the preprocessing was fitted on;
        the reference after preprocessing is derived from it here. ``adjustment`` is the
        recalibration of a recalibrated model.
        """
        self = object.__new__(cls)
        self._problem = problem
        self._covariates = covariates
        self._estimator = estimator
        self._preprocessing = tuple(preprocessing)
        self._fitted_steps = tuple(fitted_steps)
        self._fitted_estimator = fitted_estimator
        self._input_reference = input_reference
        self._horizons = tuple(horizons)
        self._tuning = tuning
        self._cv_predictions = cv_predictions
        self._development = development
        self._provenance = provenance
        self._adjustment = adjustment
        self._feature_reference = apply_steps(
            self._fitted_steps, _empty_features(input_reference)
        ).reference
        self._importance_cache = _IMPORTANCE_UNSET
        return self

    def _replace(
        self,
        *,
        development: DevelopmentSummary | None = None,
        cv_predictions: Predictions | None = None,
        horizons: Sequence[int] | None = None,
    ) -> Model:
        """Return a copy with a new development summary; the model itself never changes.

        ``horizons`` replaces the default horizons of a survival model (``develop`` passes
        the analysis's); the fitted state is the same, so the risks are too.
        """
        if horizons is not None:
            if self.outcome_type == "binary":
                raise SpecError(
                    message(
                        "A binary model was given other horizons.",
                        "A binary model gives one risk, for the whole time-at-risk.",
                        "Leave horizons out for a binary model.",
                        list(horizons),
                    )
                )
            horizons = _checked_horizons(self, horizons)
        return Model._create(
            problem=self._problem,
            covariates=self._covariates,
            estimator=self._estimator,
            preprocessing=self._preprocessing,
            fitted_steps=self._fitted_steps,
            fitted_estimator=self._fitted_estimator,
            input_reference=self._input_reference,
            horizons=self._horizons if horizons is None else horizons,
            tuning=self._tuning,
            cv_predictions=cv_predictions if cv_predictions is not None else self._cv_predictions,
            development=development if development is not None else self._development,
            provenance=self._provenance,
            adjustment=self._adjustment,
        )

    def _recalibrated(
        self,
        *,
        method: Literal["intercept", "slope"],
        intercept: float,
        slope: float,
        source: DataSource | None,
        reference_horizon: int | None = None,
    ) -> Model:
        """Return this model followed by a recalibration of its risks. Used by ``recalibrate``.

        The model itself is unchanged: same covariates, preprocessing, estimator and
        development summary. Recalibrating a model that is already recalibrated gives one
        adjustment, the two applied in turn when compatible: its method is ``"slope"``
        unless both were ``"intercept"``.
        """
        before = self._adjustment
        if before is not None:
            if before.reference_horizon != reference_horizon:
                if before.slope != 1.0 and slope != 1.0:
                    raise SpecError(
                        message(
                            "Cannot compose two survival slope recalibrations with different "
                            "reference horizons.",
                            f"The model already has a slope adjustment anchored at "
                            f"{before.reference_horizon} days at risk, while this adjustment "
                            f"is anchored at {reference_horizon} days at risk.",
                            "Recalibrate again with method='intercept', use the same horizon, "
                            "or recalibrate the original model.",
                            {"before": before.reference_horizon, "new": reference_horizon},
                        )
                    )
                if slope == 1.0 and (before.slope != 1.0 or before.reference_horizon is not None):
                    reference_horizon = before.reference_horizon
            intercept, slope = intercept + slope * before.intercept, slope * before.slope
            if before.method == "slope":
                method = "slope"
        parts = {
            name: getattr(self, f"_{name}")
            for name in (
                "problem",
                "covariates",
                "estimator",
                "preprocessing",
                "fitted_steps",
                "fitted_estimator",
                "input_reference",
                "horizons",
                "tuning",
                "development",
                "provenance",
            )
        }
        return Model._create(
            **parts,
            cv_predictions=None,
            adjustment=Adjustment(
                method=method,
                intercept=float(intercept),
                slope=float(slope),
                source=source,
                original=before.original if before is not None else self._provenance.spec_hash,
                reference_horizon=reference_horizon,
            ),
        )

    def _risk(self, features: Features, horizons: Sequence[int] | None) -> NDArray[np.float64]:
        """Return the model's risks for preprocessed covariates, recalibrated if it is."""
        adj = self._adjustment
        if adj is None:
            return np.asarray(
                self._fitted_estimator.predict_risk(features, horizons=horizons), dtype=np.float64
            )
        if self.outcome_type == "binary":
            risk = np.asarray(
                self._fitted_estimator.predict_risk(features, horizons=horizons), dtype=np.float64
            )
            return adjusted_risk(risk, adj.intercept, adj.slope, scale="logit")
        if adj.reference_horizon is not None and adj.slope != 1.0 and horizons is not None:
            asked = tuple(int(h) for h in horizons)
            if adj.reference_horizon in asked:
                risk = np.asarray(
                    self._fitted_estimator.predict_risk(features, horizons=asked), dtype=np.float64
                )
                ref_col = risk[:, asked.index(adj.reference_horizon)]
            else:
                combined = tuple(sorted(set(asked) | {adj.reference_horizon}))
                full_risk = np.asarray(
                    self._fitted_estimator.predict_risk(features, horizons=combined),
                    dtype=np.float64,
                )
                where = {day: j for j, day in enumerate(combined)}
                ref_col = full_risk[:, where[adj.reference_horizon]]
                risk = full_risk[:, [where[day] for day in asked]]
            return adjusted_risk(risk, adj.intercept, adj.slope, scale="cloglog", reference=ref_col)
        risk = np.asarray(
            self._fitted_estimator.predict_risk(features, horizons=horizons), dtype=np.float64
        )
        out = adjusted_risk(risk, adj.intercept, adj.slope, scale="cloglog")
        if adj.slope == 1.0:
            return np.where(risk <= 0.0, 0.0, out)
        return out

    def _risk_from_linear(
        self, linear: NDArray[np.float64], horizons: Sequence[int] | None
    ) -> NDArray[np.float64]:
        """Turn a linear predictor into (optionally recalibrated) risks matching `_risk`."""
        adj = self._adjustment
        if self.outcome_type == "binary":
            risk = np.asarray(1.0 / (1.0 + np.exp(-linear)), dtype=np.float64)
            return (
                risk
                if adj is None
                else adjusted_risk(risk, adj.intercept, adj.slope, scale="logit")
            )
        baseline = getattr(self._fitted_estimator, "baseline", None)
        assert baseline is not None and horizons is not None
        if adj is None:
            return np.asarray(baseline.risk(linear, horizons), dtype=np.float64)
        if adj.reference_horizon is not None and adj.slope != 1.0:
            asked = tuple(int(h) for h in horizons)
            if adj.reference_horizon in asked:
                risk = np.asarray(baseline.risk(linear, asked), dtype=np.float64)
                ref_col = risk[:, asked.index(adj.reference_horizon)]
            else:
                combined = tuple(sorted(set(asked) | {adj.reference_horizon}))
                full_risk = np.asarray(baseline.risk(linear, combined), dtype=np.float64)
                where = {day: j for j, day in enumerate(combined)}
                ref_col = full_risk[:, where[adj.reference_horizon]]
                risk = full_risk[:, [where[day] for day in asked]]
            return adjusted_risk(risk, adj.intercept, adj.slope, scale="cloglog", reference=ref_col)
        risk = np.asarray(baseline.risk(linear, horizons), dtype=np.float64)
        out = adjusted_risk(risk, adj.intercept, adj.slope, scale="cloglog")
        if adj.slope == 1.0:
            return np.where(risk <= 0.0, 0.0, out)
        return out

    def _features_for_predict(
        self, data: PredictionData | CovariateData, rows: NDArray[np.int64]
    ) -> Features:
        """Build features for prediction, pruning unused columns for sparse linear models."""
        from prognos._backends.steps import (
            FittedImputation,
            FittedLogTransform,
            FittedPresenceIndicators,
            FittedQuantileSplines,
            FittedRemoval,
            FittedRobustScaling,
            FittedScaling,
            FittedScreenedInteractions,
        )

        covariate_data = data.covariate_data if isinstance(data, PredictionData) else data
        if (
            type(self._fitted_estimator).__name__ in ("LogisticFitted", "CoxFitted")
            and not covariate_data._has_dated_events()
            and all(
                type(step)
                in (
                    FittedRemoval,
                    FittedLogTransform,
                    FittedScaling,
                    FittedRobustScaling,
                    FittedImputation,
                    FittedPresenceIndicators,
                    FittedQuantileSplines,
                    FittedScreenedInteractions,
                )
                for step in self._fitted_steps
            )
        ):
            active_ids = np.asarray(
                getattr(self._fitted_estimator, "_covariate_ids", ()), dtype=np.int64
            )
            ids = np.asarray(
                self._input_reference.column("covariate_id").to_numpy(), dtype=np.int64
            )
            if active_ids.size == 0:
                from scipy.sparse import csr_matrix

                empty = csr_matrix((len(rows), 0), dtype=np.float64)
                empty_ref = self._input_reference.take(np.empty(0, dtype=np.int64))
                return Features._from_canonical_csr(empty, empty_ref, row_ids=rows, events=None)
            needed_ids: set[int] = {int(cid) for cid in active_ids.tolist()}
            produced_ids: set[int] = set()
            for step in reversed(self._fitted_steps):
                if isinstance(step, FittedImputation):
                    for row in step._indicators:
                        cid = int(row["covariate_id"])
                        if cid in needed_ids:
                            needed_ids.add(int(row["source_covariate_id"]))
                            produced_ids.add(cid)
                elif isinstance(step, FittedPresenceIndicators):
                    for row in step._indicators:
                        cid = int(row["covariate_id"])
                        if cid in needed_ids:
                            needed_ids.add(int(row["source_covariate_id"]))
                            produced_ids.add(cid)
                elif isinstance(step, FittedQuantileSplines):
                    for row in step._bin_rows:
                        cid = int(row["covariate_id"])
                        if cid in needed_ids:
                            needed_ids.add(int(row["source_covariate_id"]))
                            produced_ids.add(cid)
                elif isinstance(step, FittedScreenedInteractions):
                    for row in step._pairs:
                        cid = int(row["covariate_id"])
                        if cid in needed_ids:
                            needed_ids.add(int(row["source_a_covariate_id"]))
                            needed_ids.add(int(row["source_b_covariate_id"]))
                            produced_ids.add(cid)
            needed_arr = np.fromiter(needed_ids, dtype=np.int64, count=len(needed_ids))
            keep = np.flatnonzero(np.isin(ids, needed_arr))
            kept_set = {int(cid) for cid in ids[keep].tolist()}
            if (
                all(int(cid) in kept_set or int(cid) in produced_ids for cid in needed_ids)
                and keep.size < ids.size
            ):
                kept_ref = self._input_reference.take(keep)
                kept_ids = ids[keep]
                use_f32 = _can_use_float32_raw(self._estimator, self._preprocessing, covariate_data)
                raw_dtype: Literal["float32", "float64"] = "float32" if use_f32 else "float64"
                matrix = covariate_data._to_csr(
                    row_ids=rows, covariate_ids=kept_ids, dtype=raw_dtype
                )
                raw = Features._from_canonical_csr(matrix, kept_ref, row_ids=rows, events=None)
                return apply_steps(self._fitted_steps, raw)
        return self._features(data, rows)

    def _features(self, data: PredictionData | CovariateData, rows: NDArray[np.int64]) -> Features:
        """Return the model's covariates for some rows of data, preprocessed as at fit.

        A covariate of the model that the data lacks is a column of zeros.
        """
        from prognos._backends.steps import FittedRemoval

        covariate_data = data.covariate_data if isinstance(data, PredictionData) else data
        ids = np.asarray(self._input_reference.column("covariate_id").to_numpy(), dtype=np.int64)
        use_f32 = _can_use_float32_raw(self._estimator, self._preprocessing, covariate_data)
        raw_dtype: Literal["float32", "float64"] = "float32" if use_f32 else "float64"
        if (
            self._fitted_steps
            and type(self._fitted_steps[0]) is FittedRemoval
            and not covariate_data._has_dated_events()
        ):
            removed = self._fitted_steps[0]._removed
            keep = np.flatnonzero(~np.isin(ids, removed))
            if keep.size < ids.size:
                kept_ref = self._input_reference.take(keep)
                kept_ids = ids[keep]
                matrix = covariate_data._to_csr(
                    row_ids=rows, covariate_ids=kept_ids, dtype=raw_dtype
                )
                raw = Features._from_canonical_csr(matrix, kept_ref, row_ids=rows, events=None)
                return apply_steps(self._fitted_steps[1:], raw)
        matrix = covariate_data._to_csr(row_ids=rows, covariate_ids=ids, dtype=raw_dtype)
        events = covariate_data._to_events(row_ids=rows, covariate_ids=ids)
        raw = Features._from_canonical_csr(
            matrix, self._input_reference, row_ids=rows, events=events
        )
        return apply_steps(self._fitted_steps, raw)

    def _family(self) -> str:
        """Return what kind of model this is, for a printed line: the estimator's name."""
        if is_from_coefficients(self):
            return f"a model from coefficients (link {getattr(self._estimator, 'link', None)})"
        return type(self._estimator).__name__

    def _summary(self) -> list[tuple[str, str]]:
        development = self._development
        used = self.importance
        link = getattr(self._estimator, "link", None)
        published = is_from_coefficients(self)
        lines = [
            (
                "Model",
                f"from coefficients, link {link}" if published else type(self._estimator).__name__,
            ),
            ("Outcome type", self.outcome_type),
            ("Problem", self._problem.name or "(unnamed)"),
            ("Developed on", development.source.name if development.source else "(unknown)"),
            (
                "Entries",
                "(none: built from coefficients)"
                if published
                else safe_count(development.n, minimum=5),
            ),
            ("Outcomes", "(none)" if published else self._outcomes_shown()),
            (
                "Covariates",
                f"{self._feature_reference.num_rows} after preprocessing"
                + (f", {used.num_rows} used" if used is not None else ""),
            ),
        ]
        if self.outcome_type == "survival":
            shown = ", ".join(str(h) for h in self._horizons) or "(none: give them to predict)"
            lines.append(("Horizons", f"{shown} days at risk"))
        if self.defaults:
            noun = "value" if len(self.defaults) == 1 else "values"
            lines.append(
                (
                    "Defaults",
                    f"{len(self.defaults)} fixed fallback {noun} for unrecorded measurements",
                )
            )
        adjustment = self._adjustment
        if adjustment is not None:
            where = adjustment.source.name if adjustment.source else "(unknown)"
            lines.append(
                (
                    "Recalibrated",
                    f"on {where}, method {adjustment.method}: intercept "
                    f"{adjustment.intercept:.4g}, slope {adjustment.slope:.4g}",
                )
            )
        return lines

    def _outcomes_shown(self) -> str:
        # A printed summary is often pasted elsewhere, so it follows the rule of a model
        # saved with a minimum cell count of 5: no count of outcomes or non-outcomes from
        # 1 to 4, in the population or (when known) the test set.
        development = self._development
        if development.n_outcomes is None or model_outcomes_withheld(development, min_cell_count=5):
            exported = development._exported_minimum
            minimum = (
                exported
                if (development.n_outcomes is None and exported is not None and exported > 0)
                else 5
            )
            return f"suppressed (fewer than {minimum} with or without the outcome)"
        return str(development.n_outcomes)

    def __str__(self) -> str:
        """Return the model family, the problem and the size of the development data."""
        return "\n".join(f"{key}: {value}" for key, value in self._summary())

    def __repr__(self) -> str:
        # No counts: a repr ends up in logs and pasted tracebacks.
        parts = [
            f"estimator={self._family()!r}",
            f"outcome_type={self.outcome_type!r}",
        ]
        if self._problem.name is not None:
            parts.append(f"problem={self._problem.name!r}")
        if self._adjustment is not None:
            parts.append("recalibrated=True")
        return f"Model({', '.join(parts)})"

    @property
    def problem(self) -> Problem:
        """The problem the model was developed for."""
        return self._problem

    @property
    def covariates(self) -> Covariates:
        """The covariates the model needs."""
        return self._covariates

    @property
    def input_reference(self) -> pa.Table:
        """Ordered covariate reference for the raw model inputs (before preprocessing).

        Columns match the expected positional column order when calling
        ``predict(model, X_csr)`` without explicit ``covariate_ids``.
        """
        return self._input_reference

    @property
    def estimator(self) -> Estimator:
        """The model specification, with the hyperparameters that were selected."""
        return self._estimator

    @property
    def defaults(self) -> dict[str, float]:
        """Fixed missing-value defaults by covariate name for ``Model.from_coefficients`` models.

        Returns an empty dict for fitted models or coefficient models without defaults.
        """
        raw_defaults = getattr(self._fitted_estimator, "defaults", None)
        if not raw_defaults:
            return {}
        name_by_id = {
            int(row["covariate_id"]): str(row["name"] or f"covariate {row['covariate_id']}")
            for row in self._input_reference.select(["covariate_id", "name"]).to_pylist()
        }
        return {
            name_by_id.get(int(cid), f"covariate {cid}"): float(val)
            for cid, val in raw_defaults.items()
        }

    @property
    def fitted_estimator(self) -> FittedEstimator:
        """The fitted state of the estimator, which turns features into risks."""
        return self._fitted_estimator

    @property
    def preprocessing(self) -> Sequence[PreprocessingStep]:
        """The preprocessing specifications, in the order they are applied.

        Their fitted state (for example the medians used to impute) is stored in the
        model file and replayed at prediction; it is not shown here.
        """
        return self._preprocessing

    @property
    def outcome_type(self) -> OutcomeType:
        """Whether the model predicts a binary or a time-to-event outcome."""
        return type(self._estimator).outcome_type

    @property
    def horizons(self) -> Sequence[int]:
        """The horizons the model reports risks at by default, in days at risk.

        For a binary model, the one horizon is the length of the time-at-risk.
        """
        return self._horizons

    @property
    def intercept(self) -> float | None:
        """The intercept of a logistic model, on the logit scale, before recalibration.

        ``None`` for models that have none, such as Cox, points-score and tree models.
        """
        value = getattr(self._fitted_estimator, "intercept", None)
        return None if value is None else float(value)

    @property
    def adjustment(self) -> Adjustment | None:
        """The recalibration applied to this model's risks, or ``None``."""
        return self._adjustment

    @property
    def baseline_hazard(self) -> pa.Table | None:
        """The cumulative baseline hazard of a Cox model.

        Columns: ``day`` (days at risk) and ``cumulative_hazard``. ``None`` for other
        models.
        """
        table: pa.Table | None = getattr(self._fitted_estimator, "baseline_hazard", None)
        return table

    @property
    def importance(self) -> pa.Table | None:
        """One row per covariate the model uses, with its coefficient or importance.

        Columns: ``covariate_id``, ``name``, ``analysis``, ``concept_id`` and ``value``.
        For regression models ``value`` is the coefficient on the scale of the
        preprocessed covariates (after normalisation), on the logit or log-hazard
        scale, and covariates with a zero coefficient are left out. Rows are ordered by
        the size of ``value``, largest first. For tree models it
        is the total gain. ``None`` for models that have no such measure.
        """
        if self._importance_cache is not _IMPORTANCE_UNSET:
            return self._importance_cache
        scores = self._fitted_estimator.importance()
        if scores is None:
            self._importance_cache = None
            return None
        import pyarrow as pa

        reference = self._feature_reference
        ids = np.asarray(reference.column("covariate_id").to_numpy(), dtype=np.int64)
        keep = [
            i for i, covariate_id in enumerate(ids.tolist()) if scores.get(covariate_id, 0.0) != 0
        ]
        keep.sort(key=lambda i: -abs(scores[int(ids[i])]))
        rows = reference.select(["covariate_id", "name", "analysis", "concept_id"]).take(
            pa.array(keep, type=pa.int64())
        )
        values = [float(scores[int(ids[i])]) for i in keep]
        table = rows.append_column("value", pa.array(values, type=pa.float64()))
        self._importance_cache = table
        return table

    @property
    def tuning(self) -> pa.Table | None:
        """One row per hyperparameter candidate with its cross-validated score.

        ``None`` if nothing was tuned.
        """
        return self._tuning

    @property
    def cv_predictions(self) -> Predictions | None:
        """Out-of-fold predictions for the training rows.

        Present only on a model returned by `fit` in this session. Never saved.
        """
        return self._cv_predictions

    @property
    def development(self) -> DevelopmentSummary:
        """Aggregates from the development data: attrition, size and performance."""
        return self._development

    @property
    def provenance(self) -> Provenance:
        """What produced this model."""
        return self._provenance

    @classmethod
    def from_coefficients(
        cls,
        problem: Problem,
        covariates: Covariates,
        *,
        coefficients: Mapping[CoefficientKey, float],
        intercept: float = 0.0,
        link: Literal["logistic", "identity", "cox"] = "logistic",
        risk_by_score: Mapping[int, float] | None = None,
        baseline_hazard: Mapping[int, float] | None = None,
        horizons: Sequence[int] | None = None,
        defaults: Mapping[CoefficientKey, float] | None = None,
    ) -> Model:
        """Build a model from published coefficients or a points score, without fitting.

        Args:
            problem: The problem the model applies to.
            covariates: The covariates the model uses.
            coefficients: Weight or points per covariate. A key is the name of an
                analysis in ``covariates`` (for an analysis that gives one covariate,
                such as a single cohort or a score), a pair of analysis name and a
                subkey, or for ``MeasurementValues`` a 3-tuple
                ``(analysis, concept_id, unit_concept_id)`` (or 4-tuple
                ``(analysis, concept_id, unit_concept_id, "below" | "within" | "above")``
                when ``as_range_groups=True``; use ``unit_concept_id=0`` when unrecorded).
                Keys can be checked without a database. An unnamed analysis goes by its
                default label. For ``CohortPresence``, the subkey may be a cohort id or a
                cohort name. For ``Demographics``, the subkey may be a readable string
                (``"age"``, ``"age:<lo>-<hi>"``, ``"sex:female"``, ``"sex:male"``,
                ``"month:<m>"``, ``"year:<y>"``, ``"race:<concept_id>"``,
                ``"ethnicity:<concept_id>"``) or its integer key (-1 for age in years,
                ``-(100 + g)`` for 5-year age group, 8507 or 8532 for sex,
                ``-(200 + m)`` for index month, ``-year`` for index year, or a
                race/ethnicity concept id). A covariate the model names that a database
                lacks is zero for everyone there unless a value is supplied in
                ``defaults``.
            intercept: The intercept. For a points score it is added to the total.
            link: ``"logistic"`` turns the linear predictor into a risk with the logistic
                function. ``"identity"`` uses it as it is. ``"cox"`` combines it with
                ``baseline_hazard``.
            risk_by_score: For a points score: the risk for each whole total score.
                A total (the intercept plus the points) within 1e-9 of a whole number
                is taken as that number, so fractional points that add up to a whole
                number find its row despite rounding in floating point. A total
                between two keys takes the risk of the lower key; scores below the
                lowest key take the lowest key's risk, and scores above the highest
                key take the highest key's risk. Cannot be combined with a ``link``
                other than the default.
            baseline_hazard: For ``link="cox"``: the cumulative baseline hazard by days
                at risk. It is a step function: the hazard by a day between two keys is
                that of the lower key, and 0 before the first key. Risks are given up to
                the last key and refused beyond it. The risk by horizon ``t`` is
                ``1 - exp(-H0(t) exp(intercept + weighted sum))``.
            horizons: Default reporting horizons (in days at risk) for ``link="cox"``.
                When omitted, uses the fixed time-at-risk length (if fixed). Binary
                links allow only ``None`` or the fixed time-at-risk horizon.
            defaults: Optional fallback values per covariate key for covariates whose
                absence does not mean zero (such as numeric ``MeasurementValues``).
                When a person has no recorded measurement (or the validation database
                lacks that measurement), the fallback value is substituted in the linear
                predictor while recorded zeros are preserved.

        Returns:
            The model. It has no preprocessing and no tuning. Its development summary
            has no performance, no source, no attrition steps, ``n`` 0 and
            ``n_outcomes`` ``None``: it was not developed on data prognos saw.

        Raises:
            SpecError: If a key names an analysis that ``covariates`` does not have, or
                does not name exactly one covariate of it, if a key names a concept in
                ``covariates.exclude_concepts`` (a descendant of one is not checked: it
                needs the vocabulary, and its coefficient applies to nobody), if
                ``risk_by_score`` is combined with another ``link``, if ``"cox"`` is
                given without ``baseline_hazard`` or with one whose days are not positive
                whole numbers or whose hazard is negative or falls, if ``link="cox"``
                uses ``incomplete_follow_up != "keep"``, if ``horizons`` is invalid, if
                ``defaults`` names a key not in ``coefficients`` or whose absence already
                means zero, or if a covariate window overlaps the time-at-risk.
            DataError: If a requested horizon lies outside a fixed time-at-risk or beyond
                the last day of ``baseline_hazard``.

        Example:
            >>> import prognos as pg
            >>> from prognos.covariates import CohortPresence, Covariates
            >>> items = CohortPresence(cohorts=[pg.Cohort(11), pg.Cohort(12)], name="rcri")
            >>> problem = pg.Problem(
            ...     target=pg.Cohort(10), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(0, 30)
            ... )
            >>> model = pg.Model.from_coefficients(
            ...     problem,
            ...     Covariates([items]),
            ...     coefficients={("rcri", 11): 1, ("rcri", 12): 1},
            ...     risk_by_score={0: 0.004, 1: 0.009, 2: 0.07},
            ... )
            >>> model.importance.num_rows
            2
        """
        expect(problem, Problem, function="Model.from_coefficients", argument="problem")
        expect(covariates, Covariates, function="Model.from_coefficients", argument="covariates")
        from prognos._backends.survival import BaselineHazard

        kind = coefficients_link(link, risk_by_score, baseline_hazard)
        if kind == "cox":
            check_survival_follow_up(problem)
        model_horizons = _validate_requested_horizons(
            "survival" if kind == "cox" else "binary", problem, horizons
        )
        baseline = (
            BaselineHazard.from_mapping(baseline_hazard)
            if kind == "cox" and baseline_hazard is not None
            else None
        )
        if baseline is not None and horizons is not None:
            baseline.at(model_horizons)
        _check_windows(problem, covariates)
        table = score_table(risk_by_score) if kind == "points" else None
        if not is_number(intercept) or not math.isfinite(float(intercept)):
            raise SpecError(
                message(
                    "Model.from_coefficients got an intercept that is not a finite number.",
                    "The intercept is added to every person's weighted sum.",
                    "Pass a number, or leave it out for 0.",
                    intercept,
                )
            )
        reference, weights = resolve_coefficients(covariates, coefficients)
        ids = np.asarray(reference.column("covariate_id").to_numpy(), dtype=np.int64)
        coef_by_id = dict(zip(ids.tolist(), weights.tolist(), strict=True))
        resolved_defaults = resolve_defaults(
            covariates, reference, defaults, coefficients_by_id=coef_by_id
        )
        from prognos._backends.coefficients import CoefficientsFitted
        from prognos.models import _FromCoefficients, _FromCoxCoefficients

        estimator = (
            _FromCoxCoefficients(link="cox") if kind == "cox" else _FromCoefficients(link=kind)
        )
        fitted = CoefficientsFitted(
            link=kind,
            intercept=float(intercept),
            covariate_ids=ids,
            coefficients=weights,
            risk_by_score=table,
            baseline=baseline,
            defaults=resolved_defaults or None,
        )
        hashed: dict[str, object] = {
            "problem": problem,
            "covariates": covariates,
            "estimator": estimator,
            "preprocessing": [],
            "intercept": float(intercept),
            "coefficients": [[int(i), float(w)] for i, w in zip(ids, weights, strict=True)],
            "risk_by_score": None if table is None else [list(r) for r in table],
        }
        if resolved_defaults:
            hashed["defaults"] = [
                [int(cid), float(val)] for cid, val in sorted(resolved_defaults.items())
            ]
        if baseline is not None:
            hashed["baseline_hazard"] = [
                [int(d), float(h)] for d, h in zip(baseline.days, baseline.cumulative, strict=True)
            ]
        if horizons is not None and kind == "cox":
            hashed["horizons"] = list(model_horizons)
        return cls._create(
            problem=problem,
            covariates=covariates,
            estimator=estimator,
            preprocessing=(),
            fitted_steps=(),
            fitted_estimator=fitted,
            input_reference=reference,
            horizons=model_horizons,
            tuning=None,
            cv_predictions=None,
            development=no_development(),
            provenance=capture_provenance(
                spec_hash=key_hash(hashed),
                source=None,
                seed=0,
            ),
        )

    def save(self, path: str | os.PathLike[str], *, min_cell_count: int = 5) -> Path:
        """Write the model to a directory of JSON and portable weight files.

        The directory contains no code and no patient-level data. Development counts
        below ``min_cell_count``, and the means of covariates present in fewer people,
        are replaced by missing values, so the directory can be shared. Models fitted
        with `SklearnClassifier` are an exception: they are
        stored locally with ``skops``, marked ``shareable: false``, and cannot be
        shared across sites or exported.

        The minimum is applied as in an export: if the development
        population or the test set has from 1 to ``min_cell_count - 1`` entries with or
        without the outcome, everything that depends on outcomes is left out together
        (the outcome counts, the covariate summary by outcome, the test performance and
        the tuning scores), because the split gives one from another. The test
        performance is written only when the test set's counts are known
        (``DevelopmentSummary.test_n``) and allowed. The coefficients and intercept are
        always written; the intercept of a model with no covariates gives the training
        outcome rate. So is a Cox model's baseline hazard, without which it gives no
        risk; its steps are the days on which training rows had the outcome.

        Args:
            path: The directory to write.
            min_cell_count: The smallest count that may be written.

        Returns:
            The directory written.

        Raises:
            SpecError: If ``min_cell_count`` is negative; nothing is written.
            NotImplementedError: If the fitted estimator cannot be saved.
        """
        target = expect_path(path, function="Model.save", argument="path")
        _persistence.save_model(self, target, min_cell_count=min_cell_count)
        return target

    def _save(
        self,
        path: str | os.PathLike[str],
        *,
        min_cell_count: int,
        withhold_outcomes: bool,
        covariate_summary: pa.Table | None = None,
        performance: pa.Table | None = None,
    ) -> None:
        """Write the model as `save` does, leaving out what depends on outcomes as told.

        Used by an export, whose decision to withhold the outcome counts covers more
        than the model knows (the training and cross-validated evaluations).
        ``covariate_summary`` and ``performance`` are what the export shows in its own
        tables; they are written as given, so the model directory agrees with them.
        """
        _persistence.save_model(
            self,
            path,
            min_cell_count=min_cell_count,
            withhold_outcomes=withhold_outcomes or None,
            covariate_summary=covariate_summary,
            performance=performance,
        )

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> Model:
        """Load a model written by `save`.

        Loading reads data only. No code from the directory is executed. The fitted
        estimator and steps are rebuilt by their specifications' ``load_fitted``.

        Args:
            path: The directory written by `save`.

        Returns:
            The model.

        Raises:
            DataError: If the directory is not a saved model or its format version is
                unknown.
            MissingDependencyError: If the model needs a library or an extension
                package that is not installed.
        """
        target = expect_path(path, function="Model.load", argument="path")
        parts = _persistence.read_model(target)
        development = DevelopmentSummary(**parts.pop("development"))
        return cls._create(**parts, cv_predictions=None, development=development)

    @classmethod
    def _load_shareable(cls, path: str | os.PathLike[str]) -> Model:
        """Load a shareable model (refusing ``shareable: false`` / ``SklearnClassifier``)."""
        parts = _persistence.read_model(path, allow_local=False)
        development = DevelopmentSummary(**parts.pop("development"))
        return cls._create(**parts, cv_predictions=None, development=development)

    def _repr_html_(self) -> str:
        rows = "".join(
            f"<tr><th style='text-align:left'>{html.escape(key)}</th>"
            f"<td>{html.escape(value)}</td></tr>"
            for key, value in self._summary()
        )
        return f"<table>{rows}</table>"


def _can_use_float32_raw(
    estimator: Estimator,
    steps: Sequence[PreprocessingStep],
    covariate_data: CovariateData,
) -> bool:
    """Return whether raw CSR matrices may stay ``float32`` without losing model precision."""
    return (
        type(estimator).__module__ == "prognos.models"
        and type(estimator).__name__
        in (
            "LogisticRegression",
            "CoxRegression",
            "XGBoost",
            "LightGBM",
            "SurvivalXGBoost",
            "SurvivalLightGBM",
        )
        and all(type(step).__module__ == "prognos.preprocessing" for step in steps)
        and not covariate_data._has_dated_events()
    )


_FIT_STATE = threading.local()


@contextlib.contextmanager
def _prepared_fit_options(
    *,
    skip_mismatch_check: bool = False,
    compute_covariate_summary: bool = True,
) -> Generator[None, None, None]:
    """Thread-local options for internal study execution via ``fit(estimator, prepared)``."""
    prev_skip = getattr(_FIT_STATE, "skip_mismatch_check", False)
    prev_cov = getattr(_FIT_STATE, "compute_covariate_summary", True)
    _FIT_STATE.skip_mismatch_check = skip_mismatch_check
    _FIT_STATE.compute_covariate_summary = compute_covariate_summary
    try:
        yield
    finally:
        _FIT_STATE.skip_mismatch_check = prev_skip
        _FIT_STATE.compute_covariate_summary = prev_cov


def _check_prepared_preprocessing(estimator: Estimator, prepared: PreparedSplit) -> None:
    """Guard against unsafe or unexpected preprocessing mismatches on a `PreparedSplit`."""
    from prognos.models import CoxRegression, LogisticRegression
    from prognos.preprocessing import Impute, Normalize, ScreenedInteractions

    est_default = tuple(estimator.default_preprocessing())
    prep_steps = tuple(prepared.preprocessing)
    if (
        isinstance(estimator, LogisticRegression | CoxRegression)
        and estimator.interactions
        and not any(isinstance(s, ScreenedInteractions) for s in prep_steps)
    ):
        est_cls = type(estimator).__name__
        raise SpecError(
            message(
                f"{est_cls}(interactions=True) cannot be combined with a PreparedSplit "
                "whose preprocessing omits ScreenedInteractions.",
                "Fitting on a PreparedSplit uses its materialized preprocessing, which would "
                "silently ignore interactions=True.",
                f"Prepare the split with for_estimator={est_cls}(interactions=True), include "
                "ScreenedInteractions() in preprocessing, or set interactions=False.",
                prep_steps,
            )
        )
    est_outcome_type = type(estimator).outcome_type
    if (
        any(isinstance(s, ScreenedInteractions) and s.outcome_type == "auto" for s in prep_steps)
        and prepared.outcome_type != est_outcome_type
    ):
        est_cls = type(estimator).__name__
        raise SpecError(
            message(
                f"ScreenedInteractions(outcome_type='auto') in this PreparedSplit was fitted "
                f"for outcome_type={prepared.outcome_type!r} and cannot be used for {est_cls} "
                f"(outcome_type={est_outcome_type!r}).",
                "With outcome_type='auto', ScreenedInteractions runs Stage-1 screening for the "
                "outcome type passed to pg.prepare() (logistic for 'binary', Cox for 'survival').",
                f"Prepare the split with pg.prepare(..., for_estimator={est_cls}()) or "
                f"pg.prepare(..., preprocessing=..., outcome_type={est_outcome_type!r}).",
                {
                    "prepared_outcome_type": prepared.outcome_type,
                    "estimator_outcome_type": est_outcome_type,
                },
            )
        )
    if prep_steps == est_default:
        return
    ref = prepared.data.covariate_data.reference
    has_non_zero_missing = False
    if "missing_means_zero" in ref.column_names and ref.num_rows > 0:
        mmz = np.asarray(ref.column("missing_means_zero").to_numpy(zero_copy_only=False))
        has_non_zero_missing = bool(np.any(~mmz.astype(np.bool_)))
    est_handles_missing = any(
        isinstance(s, Impute) or (isinstance(s, Normalize) and s.method == "robust")
        for s in est_default
    )
    prep_handles_missing = any(
        isinstance(s, Impute) or (isinstance(s, Normalize) and s.method == "robust")
        for s in prep_steps
    )
    if has_non_zero_missing and est_handles_missing and not prep_handles_missing:
        raise SpecError(
            message(
                f"{type(estimator).__name__} requires missing-value handling (Impute or "
                "Normalize(method='robust')) for covariates whose missing values do not mean "
                "zero, but this PreparedSplit was prepared without either.",
                "Without imputation or robust median-centring, missing continuous covariates "
                "(such as lab measurements) would be treated as zero or fail to fit.",
                f"Prepare the split with for_estimator={type(estimator).__name__}() or include "
                "Normalize(method='robust') or Impute() in preprocessing.",
                {"prepared": prep_steps, "estimator_default": est_default},
            )
        )
    warnings.warn(
        f"Fitting {type(estimator).__name__} on a PreparedSplit whose preprocessing "
        f"{prep_steps!r} differs from {type(estimator).__name__}.default_preprocessing() "
        f"{est_default!r}. Prepare a separate PreparedSplit if this estimator needs its "
        "own preprocessing.",
        UserWarning,
        stacklevel=3,
    )


@overload
def fit(
    estimator: Estimator,
    data: PredictionData,
    partition: Partition | None = ...,
    *,
    preprocessing: Sequence[PreprocessingStep] | None = ...,
    tuning: Tuning | None = ...,
    horizons: Sequence[int] | None = ...,
    seed: int = ...,
    threads: int = ...,
) -> Model: ...
@overload
def fit(
    estimator: Estimator,
    data: PreparedSplit,
    *,
    tuning: Tuning | None = ...,
    horizons: Sequence[int] | None = ...,
    seed: int | None = ...,
    threads: int = ...,
) -> Model: ...
def fit(
    estimator: Estimator,
    data: PredictionData | PreparedSplit,
    partition: Partition | None = None,
    *,
    preprocessing: Sequence[PreprocessingStep] | None = None,
    tuning: Tuning | None = None,
    horizons: Sequence[int] | None = None,
    seed: int | None = None,
    threads: int = 1,
) -> Model:
    """Fit a model on the training rows.

    Hyperparameters given as searches are chosen by cross-validation on the folds of
    ``partition``. Preprocessing is fitted inside each fold, so the cross-validated
    predictions are out-of-fold for preprocessing too. The final model is fitted on all
    training rows with the selected hyperparameters.

    Pass a `PreparedSplit` (from `prognos.prepare`) as ``data`` to reuse already-sliced
    and preprocessed folds across multiple estimators without redoing CSR construction
    or preprocessing.

    The cross-validated performance of the selected hyperparameters is optimistic,
    because the same folds were used to choose them. The test set gives the honest
    estimate.

    Args:
        estimator: The model specification.
        data: The labelled population and covariates (`PredictionData`), or a reusable
            `PreparedSplit` created by `prognos.prepare`.
        partition: Which rows are for training, and their folds. If omitted on
            `PredictionData`, every row is used for training, with folds drawn from
            ``seed``. Cannot be passed when ``data`` is a `PreparedSplit`.
        preprocessing: Steps to apply before the model. Defaults to the estimator's own
            (see each model's class). A list given here replaces the default; it is not
            added to it. Cannot be passed when ``data`` is a `PreparedSplit`.
        tuning: How to search. Defaults to ``Tuning()``.
        horizons: Default prediction horizons in days at risk for a survival model. When
            omitted, uses the fixed time-at-risk length (if fixed). Binary models only
            accept ``None`` or the fixed time-at-risk horizon.
        seed: Seed for everything random in the fit. Defaults to ``0`` on
            `PredictionData`, or ``data.seed`` on a `PreparedSplit`.
        threads: Number of threads to use.

    Returns:
        The fitted model.

    Raises:
        MissingDependencyError: If the estimator's library is not installed.
        SpecError: If ``horizons`` is invalid, if ``partition`` or ``preprocessing`` is
            passed alongside a `PreparedSplit`, if a `PreparedSplit` omits required
            imputation for non-zero-missing covariates, or if a survival estimator is
            fitted on a problem whose ``incomplete_follow_up`` rule is not ``"keep"``.
        DataError: If the training rows have no outcomes, or a requested horizon lies
            outside a fixed time-at-risk or beyond the fitted baseline hazard.

    Example:
        >>> import prognos as pg
        >>> model = pg.fit(pg.LogisticRegression(), data, partition)  # doctest: +SKIP
    """
    from prognos._prepared import PreparedSplit
    from prognos._split import Split, split

    expect(estimator, Estimator, function="fit", argument="estimator")
    expect_count(threads, function="fit", argument="threads")
    if isinstance(data, PreparedSplit):
        if partition is not None:
            raise SpecError(
                message(
                    "fit() does not accept partition when fitting on a PreparedSplit.",
                    "The PreparedSplit already encapsulates the training/fold partition.",
                    "Call pg.fit(estimator, prepared) without partition.",
                    repr(partition),
                )
            )
        if preprocessing is not None:
            raise SpecError(
                message(
                    "fit() does not accept preprocessing when fitting on a PreparedSplit.",
                    "Preprocessing was already fitted and materialized inside pg.prepare().",
                    "Call pg.fit(estimator, prepared) without preprocessing, or call "
                    "pg.prepare() with the preprocessing steps you want.",
                    preprocessing,
                )
            )
        if tuning is not None:
            expect(tuning, Tuning, function="fit", argument="tuning")
        used_seed = data.seed if seed is None else seed
        expect_count(used_seed, function="fit", argument="seed", minimum=0)
        if not getattr(_FIT_STATE, "skip_mismatch_check", False):
            _check_prepared_preprocessing(estimator, data)
        return data._fit_estimator(
            estimator,
            tuning=Tuning() if tuning is None else tuning,
            horizons=horizons,
            seed=used_seed,
            threads=threads,
            compute_covariate_summary=bool(getattr(_FIT_STATE, "compute_covariate_summary", True)),
        )

    expect(data, PredictionData, function="fit", argument="data")
    if partition is not None:
        expect(partition, Partition, function="fit", argument="partition")
    used_seed = 0 if seed is None else seed
    expect_count(used_seed, function="fit", argument="seed", minimum=0)
    seed = used_seed
    outcome_type = type(estimator).outcome_type
    if outcome_type == "survival":
        check_survival_follow_up(data.problem)
    model_horizons = _validate_requested_horizons(outcome_type, data.problem, horizons)
    if partition is None:
        partition = split(data, Split(test_fraction=0.0), seed=seed)
    if preprocessing is not None:
        if isinstance(preprocessing, (str, bytes)) or not isinstance(preprocessing, Sequence):
            raise SpecError(
                message(
                    "preprocessing must be a sequence of PreprocessingStep objects.",
                    "Pass a list or tuple of steps to run inside each fold.",
                    "Wrap a single step in a list, e.g. preprocessing=[RemoveRareCovariates()].",
                    type(preprocessing).__name__,
                )
            )
        for step in preprocessing:
            expect(step, PreprocessingStep, function="fit", argument="preprocessing")
        from prognos.models import CoxRegression, LogisticRegression
        from prognos.preprocessing import ScreenedInteractions

        if (
            isinstance(estimator, LogisticRegression | CoxRegression)
            and estimator.interactions
            and not any(isinstance(step, ScreenedInteractions) for step in preprocessing)
        ):
            est_cls = type(estimator).__name__
            raise SpecError(
                message(
                    f"{est_cls}(interactions=True) cannot be combined with a custom "
                    "preprocessing list that omits ScreenedInteractions.",
                    "Passing preprocessing replaces the estimator's default preprocessing, "
                    "which would silently ignore interactions=True.",
                    "Leave preprocessing=None, include ScreenedInteractions() in preprocessing, "
                    "or set interactions=False.",
                    tuple(preprocessing),
                )
            )
    if tuning is not None:
        expect(tuning, Tuning, function="fit", argument="tuning")
    steps = tuple(estimator.default_preprocessing() if preprocessing is None else preprocessing)
    tuning = Tuning() if tuning is None else tuning

    population = data.population
    _check_partition(partition, population)
    rows = np.sort(np.asarray(partition.train, dtype=np.int64))
    positions = _positions(population, rows)
    outcome = _column(population, "outcome", positions).astype(np.bool_)
    days_at_risk = _column(population, "days_at_risk", positions).astype(np.int64)
    person_ids = _column(population, "person_id", positions).astype(np.int64)
    if not outcome.any():
        raise DataError(
            message(
                "No training row has the outcome.",
                "A model cannot be fitted without outcomes.",
                "Check the outcome cohort and the time-at-risk, or use a smaller test set.",
                f"{len(rows)} training rows, 0 outcomes",
            )
        )

    covariate_data = data.covariate_data
    reference = covariate_data.reference
    ids = np.asarray(reference.column("covariate_id").to_numpy(), dtype=np.int64)
    folds = [
        np.searchsorted(rows, np.sort(np.asarray(partition.fold(k), dtype=np.int64)))
        for k in range(partition.n_folds)
    ]

    from prognos._backends.steps import FittedRemoval
    from prognos.preprocessing import RemoveRareCovariates

    has_dated = covariate_data._has_dated_events()
    use_f32 = _can_use_float32_raw(estimator, steps, covariate_data)
    raw_dtype: Literal["float32", "float64"] = "float32" if use_f32 else "float64"
    pruned_cov_ids = np.empty(0, dtype=np.int64)
    work_reference = reference
    work_ids = ids
    streamed_counts: NDArray[np.int64] | None = None
    kept_mask: NDArray[np.bool_] | None = None
    parquet_preloader: Any = None
    parquet_predictor: Any = None
    multifold_stats: dict[int, Any] | None = None
    if (
        covariate_data._path is not None
        and covariate_data._table is None
        and not has_dated
        and type(estimator).__module__ == "prognos.models"
        and type(estimator).__name__ in ("LogisticRegression", "CoxRegression")
        and can_stream_steps_to_cyclops(steps)
    ):
        pq_path = covariate_data._path
        searched_for_stats = estimator.search_space()
        need_search_stats = (
            len(folds) >= 2
            and tuning.strategy == "auto"
            and type(estimator)._adaptive_variance_search
            and list(searched_for_stats) == ["variance"]
            and isinstance(searched_for_stats["variance"], LogUniform)
        )
        init_model_kind: Literal["lr", "cox"] = (
            "cox" if type(estimator).outcome_type == "survival" else "lr"
        )
        init_penalty: Literal["lasso", "ridge"] = (
            "ridge" if getattr(estimator, "penalty", "lasso") == "ridge" else "lasso"
        )
        multifold_stats = compute_multifold_parquet_stats(
            pq_path,
            row_ids=covariate_data._map_row_ids(rows),
            folds=folds if len(folds) >= 2 else (),
            reference=work_reference,
            outcome=outcome,
            model=init_model_kind,
            penalty=init_penalty,
            days_at_risk=days_at_risk,
            compute_search_stats=need_search_stats,
            max_threads=threads,
        )

        def _preload_from_parquet(
            pos_in_rows: NDArray[np.int64],
            sub_outcome: NDArray[np.bool_],
            sub_days: NDArray[np.int64],
            est_obj: Estimator,
            step_seq: Sequence[PreprocessingStep],
            *,
            compute_search_stats: bool = False,
            fold_index: int | None = None,
            max_threads: int | None = None,
        ) -> ParquetPreloadResult | None:
            model_kind: Literal["lr", "cox"] = (
                "cox" if type(est_obj).outcome_type == "survival" else "lr"
            )
            penalty: Literal["lasso", "ridge"] = (
                "ridge" if getattr(est_obj, "penalty", "lasso") == "ridge" else "lasso"
            )
            precomputed = (
                multifold_stats.get(fold_index)
                if (
                    multifold_stats is not None
                    and fold_index is not None
                    and model_kind == init_model_kind
                    and (not compute_search_stats or penalty != "lasso" or need_search_stats)
                )
                else None
            )
            return preload_cyclops_from_parquet(
                pq_path,
                row_ids=covariate_data._map_row_ids(rows[pos_in_rows]),
                reference=work_reference,
                outcome=sub_outcome,
                model=model_kind,
                penalty=penalty,
                days_at_risk=sub_days,
                steps=step_seq,
                compute_search_stats=compute_search_stats,
                precomputed_stats=precomputed,
                max_threads=threads if max_threads is None else max_threads,
            )

        def _predict_from_parquet(
            pos_in_rows: NDArray[np.int64],
            fitted_est: object,
            fitted_step_seq: Sequence[FittedStep],
            *,
            max_threads: int | None = None,
        ) -> NDArray[np.float64] | None:
            return stream_linear_predictor_from_parquet(
                pq_path,
                row_ids=covariate_data._map_row_ids(rows[pos_in_rows]),
                data_reference=covariate_data.reference,
                fitted_estimator=fitted_est,
                fitted_steps=fitted_step_seq,
                max_threads=threads if max_threads is None else max_threads,
            )

        parquet_preloader = _preload_from_parquet
        parquet_predictor = _predict_from_parquet

    if (
        parquet_preloader is None
        and covariate_data._path is not None
        and covariate_data._table is None
        and len(steps) > 0
        and type(steps[0]) is RemoveRareCovariates
        and (float(steps[0].min_fraction) > 0.0 or (steps[0].min_count or 0) > 0)
        and not has_dated
    ):
        fold_sizes = [len(rows) - len(f) for f in folds] if len(folds) >= 2 else [len(rows)]
        min_n = min(fold_sizes)
        streamed_counts = covariate_data._try_stream_present_counts(row_ids=rows)
        if streamed_counts is not None:
            kept_mask = streamed_counts >= steps[0].threshold(min_n)
            if not bool(np.all(kept_mask)):
                import pyarrow as pa

                pruned_cov_ids = ids[~kept_mask]
                work_reference = reference.filter(pa.array(kept_mask, type=pa.bool_()))
                work_ids = ids[kept_mask]

    use_disk_fold_streaming = (
        covariate_data._path is not None
        and covariate_data._table is None
        and (len(folds) >= 2 or parquet_preloader is not None)
        and not has_dated
    )

    def _load_subset(pos_in_rows: NDArray[np.int64]) -> Features:
        sub_row_ids = rows[pos_in_rows]
        sub_csr = covariate_data._to_csr(
            row_ids=sub_row_ids, covariate_ids=work_ids, dtype=raw_dtype
        )
        return Features._from_canonical_csr(
            sub_csr, work_reference, row_ids=sub_row_ids, events=None
        )

    cv_row_loader: Any = None
    cv_total_nnz: int | None = None
    if use_disk_fold_streaming:
        from prognos._engine.native import canonical_csr

        if multifold_stats is not None:
            cv_total_nnz = int(np.sum(multifold_stats[-1][1]))
        elif streamed_counts is not None and kept_mask is not None:
            cv_total_nnz = int(np.sum(streamed_counts[kept_mask]))
        else:
            import pyarrow.parquet as pq

            assert covariate_data._path is not None
            with pq.ParquetFile(covariate_data._path) as pf:
                cv_total_nnz = (
                    int(pf.metadata.num_rows) * len(rows) // max(covariate_data.shape[0], 1)
                )
        placeholder_dtype = np.float32 if raw_dtype == "float32" else np.float64
        placeholder_csr = canonical_csr(
            np.zeros(len(rows) + 1, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=placeholder_dtype),
            (len(rows), len(work_ids)),
        )
        raw = Features._from_canonical_csr(
            placeholder_csr, work_reference, row_ids=rows, events=None
        )
        cv_row_loader = _load_subset
    else:
        events = (
            None
            if pruned_cov_ids.size > 0
            else covariate_data._to_events(
                row_ids=rows, covariate_ids=work_ids, selected_rows_only=True
            )
        )
        raw = Features._from_canonical_csr(
            covariate_data._to_csr(row_ids=rows, covariate_ids=work_ids, dtype=raw_dtype),
            work_reference,
            row_ids=rows,
            events=events,
        )

    searched = estimator.search_space()
    use_adaptive = (
        tuning.strategy == "auto"
        and type(estimator)._adaptive_variance_search
        and list(searched) == ["variance"]
        and isinstance(searched["variance"], LogUniform)
    )
    options: list[Candidate] = [] if use_adaptive else candidates(estimator, tuning, seed)
    cv_predictions: Predictions | None = None
    tuning_table: pa.Table | None = None
    selected_rounds: int | None = None
    est_name = type(estimator).__name__
    n_train_outcomes = int(outcome.sum())
    if len(folds) >= 2:
        search_desc = (
            "adaptive variance search"
            if use_adaptive
            else f"{len(options)} {'candidate' if len(options) == 1 else 'candidates'}"
        )
        logger.info(
            "Fitting %s on %s rows (%s outcomes, %d covariates; %d folds, %s)",
            est_name,
            safe_log_count(len(rows)),
            safe_outcome_count(len(rows), n_train_outcomes),
            work_reference.num_rows,
            len(folds),
            search_desc,
        )
    else:
        logger.info(
            "Fitting %s on %s rows (%s outcomes, %d covariates)",
            est_name,
            safe_log_count(len(rows)),
            safe_outcome_count(len(rows), n_train_outcomes),
            work_reference.num_rows,
        )
    with progress_scope(f"Fitting {est_name}"):
        if len(folds) >= 2:
            survival = outcome_type == "survival"
            cv_base = model_horizons or _binary_horizons(data.problem)
            cv_horizons = _cv_horizons(cv_base, days_at_risk, folds) if survival else cv_base
            grid = survival_grid(cv_horizons[-1]) if survival else ()
            days = _risk_days(cv_horizons, grid) if survival else None
            scorer = _scorer(
                tuning.metric,
                outcome_type,
                cv_horizons[-1] if survival else None,
                days=days,
                grid=grid,
            )
            if use_adaptive:
                variance_range = searched["variance"]
                assert isinstance(variance_range, LogUniform)
                options, found = auto_search_variance(
                    estimator,
                    variance_range,
                    steps,
                    raw,
                    outcome,
                    days_at_risk,
                    person_ids,
                    folds,
                    scorer=scorer,
                    seed=seed,
                    threads=threads,
                    horizons=days,
                    max_steps=1 if tuning.candidates == 1 else 50,
                    refine_steps=0 if tuning.candidates == 1 else 3,
                    row_loader=cv_row_loader,
                    total_nnz=cv_total_nnz,
                    parquet_preloader=parquet_preloader,
                )
            else:
                found = cross_validate(
                    options,
                    steps,
                    raw,
                    outcome,
                    days_at_risk,
                    person_ids,
                    folds,
                    scorer=scorer,
                    seed=seed,
                    threads=threads,
                    horizons=days,
                    row_loader=cv_row_loader,
                    total_nnz=cv_total_nnz,
                    parquet_preloader=parquet_preloader,
                    parquet_predictor=parquet_predictor,
                )
            selected = options[found.selected]
            selected_rounds = found.selected_rounds
            cv_predictions = Predictions._create(
                _prediction_table(
                    population, positions, found.risk, days=days, horizons=cv_horizons, grid=grid
                ),
                outcome_type=outcome_type,
                horizons=cv_horizons,
                label="cv",
                grid=grid,
            )
            if len(options) > 1:
                tuning_table = _tuning_table(options, found.scores, found.selected)
        elif use_adaptive or len(options) > 1:
            detail = (
                f"{partition.n_folds} folds, adaptive variance search"
                if use_adaptive
                else f"{partition.n_folds} folds, {len(options)} candidates"
            )
            raise DataError(
                message(
                    "Hyperparameters cannot be chosen without cross-validation folds.",
                    "The estimator has searches, and the partition has fewer than two folds.",
                    "Use a partition with at least two folds, or give single values.",
                    detail,
                )
            )
        else:
            selected = options[0]

        if selected_rounds is not None:
            est_cls = type(selected.estimator)
            if est_cls.with_rounds is not Estimator.with_rounds:
                final_estimator = selected.estimator.with_rounds(selected_rounds)
            else:
                final_estimator = selected.estimator._with_rounds(selected_rounds)
        else:
            final_estimator = selected.estimator

        with progress_scope(
            f"Fitting final {est_name} ({safe_log_count(len(rows))} rows x "
            f"{work_reference.num_rows:,} covariates)"
        ):
            t_final0 = time.perf_counter()
            streamed_final: ParquetPreloadResult | None = None
            if parquet_preloader is not None:
                streamed_final = parquet_preloader(
                    np.arange(len(rows), dtype=np.int64),
                    outcome,
                    days_at_risk,
                    final_estimator,
                    steps,
                    compute_search_stats=False,
                    fold_index=-1,
                    max_threads=threads,
                )
            if multifold_stats is not None:
                multifold_stats.clear()
                multifold_stats = None
            parquet_preloader = None
            parquet_predictor = None

            if streamed_final is not None:
                from scipy.sparse import csr_matrix

                fitted_steps = streamed_final.fitted_steps
                if pruned_cov_ids.size > 0:
                    assert type(fitted_steps[0]) is FittedRemoval
                    fitted_steps[0] = FittedRemoval(
                        np.concatenate([fitted_steps[0]._removed, pruned_cov_ids]).tolist()
                    )
                n_fitted_features = streamed_final.kept_reference.num_rows
                empty = csr_matrix((len(rows), n_fitted_features), dtype=np.float64)
                placeholder = Features.from_csr(empty, streamed_final.kept_reference, row_ids=rows)
                final_training = TrainingData(
                    features=placeholder,
                    outcome=outcome,
                    days_at_risk=days_at_risk,
                    validation=None,
                    seed=derive_seed(seed, "fit.final.estimator"),
                    threads=threads,
                    outcome_type=type(final_estimator).outcome_type,
                )
                final_cache = streamed_final.cache
                del streamed_final, raw
                fitted_estimator = fit_preloaded(final_estimator, final_training, final_cache)
                del final_training, final_cache
                if cv_total_nnz is not None and cv_total_nnz >= 10_000_000:
                    release_allocator_memory()
            else:
                if use_disk_fold_streaming:
                    raw = _load_subset(np.arange(len(rows), dtype=np.int64))
                raw_box = [raw]
                del raw
                fitted_steps, features = fit_steps(
                    steps,
                    TrainingData(
                        features=raw_box.pop(),
                        outcome=outcome,
                        days_at_risk=days_at_risk,
                        validation=None,
                        seed=derive_seed(seed, "fit.final.preprocessing"),
                        threads=threads,
                        outcome_type=type(final_estimator).outcome_type,
                    ),
                )
                if pruned_cov_ids.size > 0:
                    assert type(fitted_steps[0]) is FittedRemoval
                    fitted_steps[0] = FittedRemoval(
                        np.concatenate([fitted_steps[0]._removed, pruned_cov_ids]).tolist()
                    )
                n_fitted_features = features.shape[1]
                final_training = TrainingData(
                    features=features,
                    outcome=outcome,
                    days_at_risk=days_at_risk,
                    validation=None,
                    seed=derive_seed(seed, "fit.final.estimator"),
                    threads=threads,
                    outcome_type=type(final_estimator).outcome_type,
                )
                del features
                final_cache, final_training = preload_cyclops_training(
                    final_estimator, final_training
                )
                fitted_estimator = fit_preloaded(final_estimator, final_training, final_cache)
                del final_training, final_cache
                if cv_total_nnz is not None and cv_total_nnz >= 10_000_000:
                    release_allocator_memory()
            logger.debug(
                "Final %s refit completed in %.1fs", est_name, time.perf_counter() - t_final0
            )
    if outcome_type == "survival" and model_horizons:
        baseline = getattr(fitted_estimator, "baseline", None)
        if baseline is not None:
            if horizons is None and baseline.last_day < model_horizons[-1]:
                model_horizons = (baseline.last_day,)
            else:
                baseline.at(model_horizons)
        else:
            max_day = getattr(fitted_estimator, "max_day", None)
            if isinstance(max_day, int) and not isinstance(max_day, bool):
                if horizons is None and max_day < model_horizons[-1]:
                    model_horizons = (max_day,)
                else:
                    beyond = [h for h in model_horizons if h > max_day]
                    if beyond:
                        raise DataError(
                            message(
                                f"Horizon(s) {beyond} exceed the fitted follow-up range "
                                f"[1, {max_day}].",
                                f"The model was fitted on follow-up up to day {max_day}.",
                                f"Request horizons up to {max_day} days at risk.",
                                beyond,
                            )
                        )

    n_outcomes = int(outcome.sum())
    # A log is pasted elsewhere: no count from 1 to 4 of entries, or of entries with or
    # without the outcome (the rule of printed summaries).
    logger.info(
        "Fitted %s on %s rows with %s outcomes and %s covariates",
        type(estimator).__name__,
        safe_log_count(len(rows)),
        safe_outcome_count(len(rows), n_outcomes),
        f"{n_fitted_features:,}",
    )
    hashed_spec: dict[str, Any] = {
        "problem": data.problem,
        "covariates": data.covariates,
        "estimator": final_estimator,
        "preprocessing": steps,
    }
    if horizons is not None and outcome_type == "survival":
        hashed_spec["horizons"] = list(model_horizons)
    return Model._create(
        problem=data.problem,
        covariates=data.covariates,
        estimator=final_estimator,
        preprocessing=steps,
        fitted_steps=fitted_steps,
        fitted_estimator=fitted_estimator,
        input_reference=reference,
        horizons=model_horizons,
        tuning=tuning_table,
        cv_predictions=cv_predictions,
        development=DevelopmentSummary(
            source=data.source,
            attrition=data.attrition,
            n=population.num_rows,
            n_outcomes=int(_column(population, "outcome", None).astype(np.bool_).sum()),
            performance=None,
            covariate_summary=data.covariate_summary(),
        ),
        provenance=capture_provenance(
            spec_hash=key_hash(hashed_spec),
            source=data.source,
            seed=seed,
        ),
    )


@overload
def predict(
    model: Model,
    source: PreparedTestSet | PreparedSplit,
    *,
    horizons: Sequence[int] | None = ...,
    label: Label | None = ...,
) -> Predictions: ...
@overload
def predict(
    model: Model,
    source: PredictionData,
    *,
    rows: Sequence[int] | NDArray[np.integer[Any]] | None = ...,
    horizons: Sequence[int] | None = ...,
    label: Label | None = ...,
) -> Predictions: ...
@overload
def predict(
    model: Model,
    source: CdmDatabase,
    *,
    target: Cohort | None = ...,
    outcome: Cohort | None = ...,
    cohorts: Mapping[int, Cohort] | None = ...,
    horizons: Sequence[int] | None = ...,
    cache: str | os.PathLike[str] | None = ...,
) -> Predictions: ...
@overload
def predict(
    model: Model,
    source: spmatrix | sparray,
    *,
    covariate_ids: Sequence[int] | NDArray[np.integer[Any]] | None = ...,
    horizons: Sequence[int] | None = ...,
) -> Predictions: ...
def predict(
    model: Model,
    source: PredictionData | CdmDatabase | PreparedTestSet | PreparedSplit | spmatrix | sparray,
    *,
    rows: Sequence[int] | NDArray[np.integer[Any]] | None = None,
    target: Cohort | None = None,
    outcome: Cohort | None = None,
    cohorts: Mapping[int, Cohort] | None = None,
    covariate_ids: Sequence[int] | NDArray[np.integer[Any]] | None = None,
    horizons: Sequence[int] | None = None,
    label: Label | None = None,
    cache: str | os.PathLike[str] | None = None,
) -> Predictions:
    """Predict the risk for cohort entries, replaying the model's covariates and preprocessing.

    There are four uses. Given extracted data (`PredictionData`), it predicts for
    rows whose outcomes are known, ready to be evaluated. Given a `PreparedTestSet` or
    `PreparedSplit`, it predicts directly on cached test features (using zero-copy
    linear scoring when supported). Given a database (`CdmDatabase`), it predicts for
    new people by extracting the model's covariates, applying the model's population
    rules, and recording attrition. Given a SciPy sparse matrix (for example
    ``scipy.sparse.csr_matrix``), it predicts directly from the sparse feature matrix as
    ``label="new"`` without building a database or Arrow tables.

    Args:
        model: The fitted model.
        source: Extracted `PredictionData`, a `PreparedTestSet` or `PreparedSplit`, a
            database (`CdmDatabase`), or a 2D SciPy sparse matrix.
        rows: With data: the ``row_id`` values to predict for. Defaults to every row.
            A ``row_id`` numbers the entries of one extraction, so the rows must come
            from this data, usually from a partition made by ``split`` from it. prognos
            cannot tell row ids of another extraction of the same database from this
            one's: a plain array carries no trace of where it came from, so such rows
            are predicted for whichever entries have those numbers here. Rows outside
            the data are refused.
        target: With a database: the cohort to predict for, a cohort of this
            database, never read through ``cohorts``. Defaults to the model's own
            target, read through ``cohorts``. The model's rules on first entry and
            prior observation are applied.
        outcome: With a database: the outcome cohort, a cohort of this database,
            never read through ``cohorts``. When given, the model's prior-outcome rule
            is applied using outcomes up to the index date, so people who already had
            the outcome are not predicted for. When omitted, that rule cannot be
            applied and the attrition says so; the model's outcome is not read.
        cohorts: With a database: where the model's cohorts are in this database: for
            each cohort of the model, keyed by its id in the model, the cohort to read
            here. It covers the model's target and the cohorts it uses as covariates.
            A key must be the id of a cohort of the model.
        covariate_ids: With a SciPy sparse matrix: integer covariate id for each column
            of ``source``, aligned against the model's covariates. When omitted,
            ``source`` must have the same number of columns as the model's training
            input in the same order.
        horizons: For survival models, the horizons at which to give the risk, in days
            at risk counted from the first day at risk (see
            `Predictions.horizons`). Defaults to the model's horizons. A binary
            model gives one risk, for the whole time-at-risk, so for it only the
            model's own horizon may be given.
        label: With data: a name for these rows in the evaluation. When ``rows`` is
            given it defaults to ``"test"``, the usual case (``rows=partition.test``).
            When every row is predicted it defaults to ``"validation"``, unless the data
            is the model's own development data (the same database, problem and number
            of entries), where every row includes the training rows: then a label must
            be given. Predictions from a database or sparse matrix are always ``"new"``.
        cache: With a database: directory for cached extractions.

    Returns:
        Risks, with the observed outcomes when the source was extracted data.

    Raises:
        SpecError: If an argument is given that does not apply to the source, if a
            binary model is given other horizons, if every row of the development data is
            predicted without a label, or if a key of ``cohorts`` names no cohort of the
            model or two cohorts the model uses as covariates are read from one cohort
            here.
        DataError: If the data was extracted with different covariates from the
            model's, or labelled with a different time-at-risk (its outcomes would then
            not be the outcome the model predicts), if a sparse matrix has the wrong
            column count or non-finite values, or if a horizon lies outside the
            time-at-risk.
        CohortError: If the target cohort, or the outcome cohort when one is given, is
            missing or empty.

    Example:
        >>> import prognos as pg
        >>> model = pg.Model.load("gi_bleed_model")  # doctest: +SKIP
        >>> risks = pg.predict(  # doctest: +SKIP
        ...     model, cdm, target=pg.Cohort(7), outcome=pg.Cohort(3)
        ... )
        >>> risks.to_arrow()  # doctest: +SKIP
    """
    from scipy.sparse import issparse

    expect(model, Model, function="predict", argument="model")
    if label is not None and label not in (
        "train",
        "cv",
        "test",
        "validation",
        "recalibrated",
        "new",
    ):
        raise SpecError(
            message(
                f"Unknown prediction label: {label!r}.",
                "The label identifies which rows the predictions are for.",
                "Pass one of 'train', 'cv', 'test', 'validation', 'recalibrated', or 'new'.",
                label,
            )
        )
    if issparse(source):
        _check_arguments_apply_csr(
            {
                "rows": rows,
                "label": label,
                "target": target,
                "outcome": outcome,
                "cohorts": cohorts,
                "cache": cache,
            }
        )
        return _predict_csr(model, source, covariate_ids=covariate_ids, horizons=horizons)
    if isinstance(source, np.ndarray):
        raise SpecError(
            message(
                "predict does not accept a dense NumPy ndarray directly.",
                "OMOP patient-level feature matrices are kept sparse to avoid dense memory blowup.",
                "Convert the array with scipy.sparse.csr_matrix(X) (or wrap with "
                "PredictionData.from_csr) before calling predict().",
                f"ndarray(shape={source.shape}, dtype={source.dtype})",
            )
        )
    from prognos._prepared import PreparedSplit, PreparedTestSet

    if isinstance(source, (PreparedTestSet, PreparedSplit)):
        wrong = [
            name
            for name, val in (
                ("rows", rows),
                ("target", target),
                ("outcome", outcome),
                ("cohorts", cohorts),
                ("covariate_ids", covariate_ids),
                ("cache", cache),
            )
            if val is not None
        ]
        if wrong:
            raise SpecError(
                message(
                    f"predict got {', '.join(wrong)}, which do not apply to "
                    f"{type(source).__name__}.",
                    "The test rows and features are already materialized in the prepared object.",
                    "Leave those arguments out and pass only horizons or label.",
                    wrong,
                )
            )
        if isinstance(source, PreparedTestSet):
            return source.predict(model, horizons=horizons, label=label)
        ts = source.test_set
        if ts is None:
            raise DataError(
                message(
                    "This PreparedSplit has an empty test set.",
                    "partition.test contains no rows to predict on.",
                    "Create a partition with test_fraction > 0, or predict on explicit data rows.",
                    0,
                )
            )
        return ts.predict(model, horizons=horizons, label=label)

    expect(
        source,
        (PredictionData, CdmDatabase, PreparedTestSet, PreparedSplit),
        function="predict",
        argument="source",
    )
    assert isinstance(source, (PredictionData, CdmDatabase))
    _check_arguments_apply(
        source,
        {
            "target": target,
            "outcome": outcome,
            "cohorts": cohorts,
            "cache": cache,
            "covariate_ids": covariate_ids,
        },
        {"rows": rows, "label": label, "covariate_ids": covariate_ids},
    )
    if not isinstance(source, PredictionData):
        return _predict_new(
            model,
            source,
            target=target,
            outcome=outcome,
            cohorts=cohorts,
            horizons=horizons,
            cache=cache,
        )
    if source.covariates.analyses and codec_hash(source.covariates) != codec_hash(model.covariates):
        raise DataError(
            message(
                "The data was extracted with different covariates from the model's.",
                "The model can only be applied to the covariates it was developed on.",
                "Extract again with covariates=model.covariates.",
                source.covariates,
            )
        )
    _check_same_problem(model, source)
    used_horizons = _checked_horizons(model, horizons)
    population = source.population
    if label is None:
        label = "test" if rows is not None else _label_for_every_row(model, source)
    if rows is None:
        rows = np.sort(_column(population, "row_id", None).astype(np.int64))
    else:
        if isinstance(rows, Partition):
            raise SpecError(
                message(
                    "rows must be a sequence or array of row_id integers, not a Partition.",
                    "A Partition holds train, test, and fold row_ids separately.",
                    "Pass partition.test, partition.train, or partition.fold(k).",
                    repr(rows),
                )
            )
        if isinstance(rows, (str, bytes)):
            raise SpecError(
                message(
                    "rows must be a sequence or array of row_id integers.",
                    "Pass row_id integers selecting which rows of data to predict.",
                    "Pass partition.test or a list/array of integer row_ids.",
                    rows,
                )
            )
        raw_rows = np.asarray(rows)
        if raw_rows.ndim != 1 or (
            raw_rows.size > 0
            and (raw_rows.dtype == np.bool_ or not np.issubdtype(raw_rows.dtype, np.integer))
        ):
            raise SpecError(
                message(
                    "rows must be a 1D sequence or integer array of row_id values.",
                    "Each entry selects one row of data.population by its integer row_id.",
                    "Pass partition.test or a 1D array/list of integer row_ids.",
                    (raw_rows.shape, str(raw_rows.dtype)),
                )
            )
        rows = raw_rows.astype(np.int64, copy=False)
        if not _all_unique_int(rows):
            raise DataError(
                message(
                    "The row ids contain duplicates.",
                    "Each entry can be predicted at most once per call.",
                    "Pass unique row ids, for example from partition.test.",
                    int(rows.size - np.unique(rows).size),
                )
            )
    positions = _positions(population, rows)
    cov_data = source.covariate_data
    if not source.covariates.analyses:
        _warn_if_no_covariate_overlap(model, cov_data)
    if (
        cov_data._path is not None
        and cov_data._table is None
        and not cov_data._has_dated_events()
        and _can_use_float32_raw(model.estimator, model.preprocessing, cov_data)
    ):
        streamed_lp = stream_linear_predictor_from_parquet(
            cov_data._path,
            row_ids=cov_data._map_row_ids(rows),
            data_reference=cov_data.reference,
            fitted_estimator=model._fitted_estimator,
            fitted_steps=model._fitted_steps,
        )
        if streamed_lp is not None:
            if model.outcome_type == "survival":
                grid = survival_grid(used_horizons[-1])
                days = _risk_days(used_horizons, grid)
                risk = model._risk_from_linear(streamed_lp, days)
            else:
                grid, days = (), None
                risk = model._risk_from_linear(streamed_lp, used_horizons)
            return Predictions._create(
                _prediction_table(
                    population, positions, risk, days=days, horizons=used_horizons, grid=grid
                ),
                outcome_type=model.outcome_type,
                horizons=used_horizons,
                label=label,
                grid=grid,
            )
    features = model._features_for_predict(source, rows)
    return _predictions(model, population, positions, features, used_horizons, label)


def _predictions(
    model: Model,
    population: pa.Table,
    positions: NDArray[np.int64],
    features: Features,
    horizons: tuple[int, ...],
    label: Label,
    attrition: Attrition | None = None,
) -> Predictions:
    """Return the model's predictions for some rows of a population, by its outcome type.

    A survival model gives the risk by each horizon and by each day of the grid that
    follows from the last horizon (`survival_grid`), from one call of the model.
    """
    if model.outcome_type == "survival":
        grid = survival_grid(horizons[-1])
        days = _risk_days(horizons, grid)
        risk = model._risk(features, days)
    else:
        grid, days = (), None
        risk = model._risk(features, horizons)
    return Predictions._create(
        _prediction_table(population, positions, risk, days=days, horizons=horizons, grid=grid),
        outcome_type=model.outcome_type,
        horizons=horizons,
        label=label,
        attrition=attrition,
        grid=grid,
    )


def _warn_if_no_covariate_overlap(model: Model, cov_data: CovariateData) -> None:
    """Warn when externally supplied CSR covariates share no ids with the model."""
    model_ids = np.asarray(
        model._input_reference.column("covariate_id").to_numpy(zero_copy_only=False),
        dtype=np.int64,
    )
    data_ids = np.asarray(
        cov_data.reference.column("covariate_id").to_numpy(zero_copy_only=False),
        dtype=np.int64,
    )
    if model_ids.size > 0 and data_ids.size > 0 and np.intersect1d(model_ids, data_ids).size == 0:
        warnings.warn(
            "None of the input covariate_ids match the model's input_reference; "
            "every model feature will be treated as zero or missing. Pass matching "
            "covariate_ids (see model.input_reference) or omit covariate_ids to align by position.",
            UserWarning,
            stacklevel=3,
        )


def _check_arguments_apply_csr(not_applicable: Mapping[str, object]) -> None:
    wrong = [name for name, value in not_applicable.items() if value is not None]
    if not wrong:
        return
    raise SpecError(
        message(
            f"predict got {', '.join(wrong)}, which do not apply to a sparse matrix.",
            "Predicting directly on a SciPy sparse matrix scores every row as label='new' "
            "and reads no database.",
            "Leave those arguments out, or wrap the matrix with PredictionData.from_csr first.",
            wrong,
        )
    )


def _predict_csr(
    model: Model,
    matrix: Any,  # noqa: ANN401
    *,
    covariate_ids: Sequence[int] | NDArray[np.integer[Any]] | None,
    horizons: Sequence[int] | None,
) -> Predictions:
    """Predict directly from a 2D SciPy sparse matrix as ``label='new'``."""
    import pyarrow as pa

    from prognos._data import _covariate_data_from_csr
    from prognos._db.population import SEX_CATEGORIES, population_schema

    used_horizons = _checked_horizons(model, horizons)
    model_ids = np.asarray(
        model._input_reference.column("covariate_id").to_numpy(zero_copy_only=False),
        dtype=np.int64,
    )
    if covariate_ids is None:
        shape = getattr(matrix, "shape", ())
        if len(shape) == 2 and int(shape[1]) != int(model_ids.size):
            raise DataError(
                message(
                    f"The sparse matrix has {shape[1]} columns, but the model expects "
                    f"{model_ids.size} covariates.",
                    "Without covariate_ids, columns must match the model's training input "
                    "in order.",
                    f"Pass a matrix with {model_ids.size} columns, or pass covariate_ids=... "
                    "to align columns by id.",
                    (int(shape[1]), int(model_ids.size)),
                )
            )
        cov_ids: Sequence[int] | NDArray[np.integer[Any]] = model_ids
    else:
        cov_ids = covariate_ids
    cov_data = _covariate_data_from_csr(matrix, covariate_ids=cov_ids)
    if covariate_ids is not None:
        _warn_if_no_covariate_overlap(model, cov_data)
    n_rows = cov_data._n_rows
    rows = np.arange(n_rows, dtype=np.int64)
    features = model._features_for_predict(cov_data, rows)
    sex_dict = pa.DictionaryArray.from_arrays(
        pa.array(np.full(n_rows, SEX_CATEGORIES.index("unknown"), dtype=np.int8), type=pa.int8()),
        pa.array(SEX_CATEGORIES, type=pa.string()),
    )
    population = pa.table(
        [
            pa.array(np.arange(n_rows, dtype=np.int32), type=pa.int32()),
            pa.array(np.arange(n_rows, dtype=np.int64), type=pa.int64()),
            pa.nulls(n_rows, type=pa.date32()),
            pa.nulls(n_rows, type=pa.bool_()),
            pa.nulls(n_rows, type=pa.int32()),
            pa.nulls(n_rows, type=pa.int32()),
            pa.nulls(n_rows, type=pa.bool_()),
            pa.nulls(n_rows, type=pa.int32()),
            pa.nulls(n_rows, type=pa.int16()),
            sex_dict,
            pa.nulls(n_rows, type=pa.string()),
            pa.nulls(n_rows, type=pa.string()),
        ],
        schema=population_schema(),
    )
    return _predictions(model, population, rows, features, used_horizons, "new")


def _check_arguments_apply(
    source: PredictionData | CdmDatabase,
    database_only: Mapping[str, object],
    data_only: Mapping[str, object],
) -> None:
    """Raise if an argument of ``predict`` is given that does not apply to the source."""
    with_data = isinstance(source, PredictionData)
    wrong = [
        name
        for name, value in (database_only if with_data else data_only).items()
        if value is not None
    ]
    if not wrong:
        return
    if with_data:
        why = (
            "The data was already extracted, with its own cohorts; these arguments only "
            "choose what to extract from a database."
        )
        fix = (
            "Leave them out, or extract again with the cohorts you want, or pass the "
            "database instead of the data."
        )
    else:
        why = "Rows and labels refer to extracted data; predictions from a database are 'new'."
        fix = "Leave them out, or extract the data first and pass it instead of the database."
    raise SpecError(
        message(
            f"predict got {', '.join(wrong)}, which do not apply to "
            f"{'data' if with_data else 'a database'}.",
            why,
            fix,
            wrong,
        )
    )


def _predict_new(
    model: Model,
    cdm: CdmDatabase,
    *,
    target: Cohort | None,
    outcome: Cohort | None,
    cohorts: Mapping[int, Cohort] | None,
    horizons: Sequence[int] | None,
    cache: str | os.PathLike[str] | None,
) -> Predictions:
    """Predict for the entries of a target cohort in a database, whose outcome is not known.

    The model's covariates are extracted for the target cohort and the population rules
    that need no follow-up are applied (``prognos._data.extract_new``); the risks are the
    model's, through `Model._risk`, so a recalibration is applied too.
    """
    from prognos._data import checked_cohort_mapping, covariate_cohorts, extract_new

    for name, value in (("target", target), ("outcome", outcome)):
        if value is not None:
            expect(value, Cohort, function="predict", argument=name)
    used_horizons = _checked_horizons(model, horizons)
    own = model.problem
    mapping = checked_cohort_mapping(
        cohorts,
        known=[own.target, own.outcome, *covariate_cohorts(model.covariates)],
        covariate_groups=[covariate_cohorts(model.covariates)],
        what="the model",
    )
    # Prospective prediction does not inherit the development cohort's historical
    # accrual window (start_date / end_date); the target cohort itself defines who to score.
    scoring_problem = dataclasses.replace(own, start_date=None, end_date=None)
    people = extract_new(
        scoring_problem,
        cdm,
        model.covariates,
        target=target,
        outcome=outcome,
        cohorts=mapping,
        cache=cache,
    )
    population = people.population
    rows = np.arange(population.num_rows, dtype=np.int64)
    predictions = _predictions(
        model,
        population,
        rows,
        model._features_for_predict(people.covariate_data, rows),
        used_horizons,
        "new",
        attrition=people.attrition,
    )
    logger.info(
        "Predicted for %s new entries from %s",
        safe_log_count(population.num_rows),
        people.source.name,
    )
    return predictions


def _check_same_problem(model: Model, data: PredictionData) -> None:
    """Raise if the data's outcomes are labelled for another time-at-risk than the model's.

    The model predicts the outcome within its own time-at-risk; outcomes labelled for
    another window are a different outcome, so the risks could not be compared with them.
    Different cohort ids are allowed: another database numbers its cohorts its own way.
    """
    theirs, ours = data.problem.time_at_risk, model.problem.time_at_risk
    if theirs != ours:
        raise DataError(
            message(
                "The data was labelled with a different time-at-risk from the model's.",
                "The model gives the risk of the outcome within its own time-at-risk, so "
                "outcomes labelled for another window cannot be compared with its risks.",
                "Extract the data with the model's problem, for example "
                "dataclasses.replace(problem, time_at_risk=model.problem.time_at_risk).",
                f"data {theirs}, model {ours}",
            )
        )
    if model.outcome_type == "survival":
        check_survival_follow_up(data.problem)


def _checked_horizons(model: Model, horizons: Sequence[int] | None) -> tuple[int, ...]:
    """Return the horizons to predict at; for a binary model only its own one is allowed.

    For a survival model: the horizons given, or the model's, as increasing whole days
    at risk from 1, none beyond the end of a time-at-risk of fixed length.
    """
    if model.outcome_type == "survival":
        return _survival_horizons(model, horizons)
    own = tuple(model.horizons)
    if horizons is not None:
        bad_seq = (
            isinstance(horizons, (str, bytes))
            or not isinstance(horizons, Sequence)
            or not all(is_int(h) for h in horizons)
            or tuple(int(h) for h in horizons if isinstance(h, int)) != own
        )
        if bad_seq:
            got: object = (
                horizons
                if isinstance(horizons, (str, bytes)) or not isinstance(horizons, Sequence)
                else {"asked": list(horizons), "model": list(own)}
            )
            raise SpecError(
                message(
                    "A binary model was asked for risks at other horizons.",
                    "A binary model gives one risk, for the whole time-at-risk; it has no "
                    "risk at other days.",
                    "Leave horizons out, or fit a survival model such as CoxRegression.",
                    got,
                )
            )
    return own


def _validate_requested_horizons(
    outcome_type: OutcomeType, problem: Problem, horizons: Sequence[object] | None
) -> tuple[int, ...]:
    """Validate and normalise optional ``horizons`` against ``outcome_type`` and ``problem``."""
    own = _binary_horizons(problem)
    if outcome_type == "binary":
        if horizons is not None:
            bad_seq = (
                isinstance(horizons, (str, bytes))
                or not isinstance(horizons, Sequence)
                or not all(is_int(h) for h in horizons)
                or tuple(int(h) for h in horizons if isinstance(h, int)) != own
            )
            if bad_seq:
                got: object = (
                    horizons
                    if isinstance(horizons, (str, bytes)) or not isinstance(horizons, Sequence)
                    else list(horizons)
                )
                raise SpecError(
                    message(
                        "A binary model was given other horizons.",
                        "A binary model gives one risk, for the whole time-at-risk; it has "
                        "no risk at other days.",
                        "Leave horizons out, or fit a survival model such as CoxRegression.",
                        got,
                    )
                )
        return own
    if horizons is None:
        return own
    if isinstance(horizons, (str, bytes)) or not isinstance(horizons, Sequence) or not horizons:
        raise SpecError(
            message(
                "Invalid survival horizons.",
                "Survival horizons must be a non-empty sequence of whole days at risk from 1.",
                "Pass horizons, such as horizons=[365, 730].",
                horizons,
            )
        )
    return _survival_horizons_from(problem, horizons)


def _survival_horizons_from(problem: Problem, asked: Sequence[object]) -> tuple[int, ...]:
    """Validate, deduplicate and sort explicit survival horizons against ``problem``."""
    bad = [h for h in asked if not is_int(h) or not isinstance(h, int) or h < 1]
    if bad:
        raise SpecError(
            message(
                "A horizon is not a whole number of days at risk from 1.",
                "Horizon h means by the end of the h-th day at risk, the first day at risk "
                "being day 1.",
                "Pass positive whole numbers of days.",
                bad,
            )
        )
    used = tuple(sorted({int(h) for h in asked if isinstance(h, int)}))
    length = _binary_horizons(problem)
    if length and used[-1] > length[0]:
        raise DataError(
            message(
                f"A horizon lies outside the time-at-risk, which has {length[0]} days.",
                "The model was fitted on outcomes within the time-at-risk; it has no risk "
                "beyond its last day.",
                f"Ask for horizons up to {length[0]}.",
                [h for h in used if h > length[0]],
            )
        )
    return used


def _survival_horizons(model: Model, horizons: Sequence[int] | None) -> tuple[int, ...]:
    """Return the horizons of a survival prediction, sorted, or raise if one is invalid."""
    asked = model.horizons if horizons is None else horizons
    if isinstance(asked, (str, bytes)) or not isinstance(asked, Sequence) or not asked:
        raise SpecError(
            message(
                "A survival model was asked for risks without horizons.",
                "A time-to-event model gives the risk by a number of days at risk, and "
                "this model has no default horizons (its time-at-risk ends on the cohort "
                "end).",
                "Pass horizons, such as horizons=[365, 730].",
                asked,
            )
        )
    return _survival_horizons_from(model.problem, asked)


def survival_grid(last: int) -> tuple[int, ...]:
    """Return the grid of days at risk for the integrated Brier score.

    Twenty evenly spaced days up to the last horizon: ``round(k * last / 20)`` for k = 1
    to 20 (Python's rounding, half to even), duplicates dropped, and day 0, which is not a
    day at risk, left out (it occurs only when the last horizon is below 3 days).
    """
    return tuple(sorted({round(k * last / 20) for k in range(1, 21)} - {0}))


def _risk_days(horizons: Sequence[int], grid: Sequence[int]) -> tuple[int, ...]:
    """Return the days a survival risk is computed by: the horizons and the grid, sorted."""
    return tuple(sorted(set(horizons) | set(grid)))


def _cv_horizons(
    horizons: tuple[int, ...], days_at_risk: NDArray[np.int64], folds: Sequence[NDArray[np.int64]]
) -> tuple[int, ...]:
    """Return the horizons of the cross-validated risks of a survival model.

    The model's horizons that every fold's baseline hazard covers: a fold is fitted
    without its held-out rows, so its baseline hazard ends at the longest follow-up of
    the others. When none is covered (or the time-at-risk ends on the cohort end), the
    last day every fold covers.
    """
    everyone = np.ones(len(days_at_risk), dtype=np.bool_)
    covered = int(np.max(days_at_risk)) if len(days_at_risk) else 1
    for held in folds:
        others = everyone.copy()
        others[held] = False
        if others.any():
            covered = min(covered, int(np.max(days_at_risk[others])))
    kept = tuple(h for h in horizons if h <= covered)
    return kept or (covered,)


def _label_for_every_row(model: Model, data: PredictionData) -> Label:
    """Return the label for predicting every row, or raise if no default is truthful."""
    development = model.development
    if development.source is None or data.source is None or data.source != development.source:
        return "validation"
    # The same database: whatever the problem or the population rules of this data, its
    # people can include the ones the model was fitted on.
    raise SpecError(
        message(
            "Every row of data from the model's development database is predicted without a label.",
            "These rows can include the people the model was fitted on, so they are "
            "neither a test set nor a validation, and no default label would be true.",
            "Pass rows=partition.test (labelled 'test'), or say what the rows are, for "
            "example label='train' when the model was fitted on every row.",
            development.source.name,
        )
    )


logger = logging.getLogger("prognos")


def _empty_features(reference: pa.Table) -> Features:
    """Return features with no rows and one column per row of ``reference``."""
    from scipy.sparse import csr_matrix

    matrix = csr_matrix((0, reference.num_rows), dtype=np.float64)
    return Features.from_csr(matrix, reference, row_ids=np.empty(0, dtype=np.int64))


def _column(
    population: pa.Table, name: str, positions: NDArray[np.int64] | None
) -> NDArray[np.generic]:
    """Return one population column as an array, for all rows or for some positions."""
    values: NDArray[np.generic] = population.column(name).to_numpy(zero_copy_only=False)
    return values if positions is None else values[positions]


def _all_unique_int(arr: NDArray[Any]) -> bool:
    """Return True when every integer entry in a 1D array is unique (O(n) fast path if sorted)."""
    if arr.size <= 1:
        return True
    if bool(np.all(arr[1:] > arr[:-1])):
        return True
    return int(np.unique(arr).size) == int(arr.size)


def _positions(population: pa.Table, rows: NDArray[np.int64]) -> NDArray[np.int64]:
    """Return where each ``row_id`` of ``rows`` is in the population table."""
    row_ids = np.asarray(_column(population, "row_id", None), dtype=np.int64)
    n_pop = int(row_ids.size)
    if len(rows) == 0:
        return np.empty(0, dtype=np.int64)
    if n_pop > 0 and (n_pop == 1 or bool(np.all(row_ids[1:] > row_ids[:-1]))):
        if int(row_ids[0]) == 0 and int(row_ids[-1]) == n_pop - 1:
            if int(np.min(rows)) >= 0 and int(np.max(rows)) < n_pop:
                return np.asarray(rows, dtype=np.int64)
            missing = rows[(rows < 0) | (rows >= n_pop)]
            raise DataError(
                message(
                    "Some rows are not in the data.",
                    "Every row_id must be one of the population's.",
                    "Pass row ids from data.population or from the partition made on this data.",
                    missing[:5].tolist(),
                )
            )
        found = np.searchsorted(row_ids, rows)
        positions: NDArray[np.int64] = np.minimum(found, n_pop - 1)
    else:
        order = np.argsort(row_ids, kind="stable")
        found = np.searchsorted(row_ids[order], rows)
        found = np.minimum(found, n_pop - 1) if n_pop else found
        positions = order[found] if n_pop else found
    if n_pop == 0 or not np.array_equal(row_ids[positions], rows):
        missing = rows if n_pop == 0 else rows[row_ids[positions] != rows]
        raise DataError(
            message(
                "Some rows are not in the data.",
                "Every row_id must be one of the population's.",
                "Pass row ids from data.population or from the partition made on this data.",
                missing[:5].tolist(),
            )
        )
    return positions


def _check_partition(partition: Partition, population: pa.Table) -> None:
    """Raise if the partition was not made on this population."""
    parts = partition.to_arrow()
    pop_r = np.asarray(_column(population, "row_id", None), dtype=np.int64)
    pop_p = np.asarray(_column(population, "person_id", None), dtype=np.int64)
    part_r = np.asarray(_column(parts, "row_id", None), dtype=np.int64)
    part_p = np.asarray(_column(parts, "person_id", None), dtype=np.int64)

    if pop_r.size == part_r.size:
        # Fast path: both already strictly sorted by row_id (the common case).
        if np.array_equal(pop_r, part_r) and np.array_equal(pop_p, part_p):
            return
        if pop_r.size > 1 and not bool(np.all(pop_r[:-1] < pop_r[1:])):
            o1 = np.argsort(pop_r, kind="mergesort")
            pop_r, pop_p = pop_r[o1], pop_p[o1]
        if part_r.size > 1 and not bool(np.all(part_r[:-1] < part_r[1:])):
            o2 = np.argsort(part_r, kind="mergesort")
            part_r, part_p = part_r[o2], part_p[o2]
        if np.array_equal(pop_r, part_r) and np.array_equal(pop_p, part_p):
            return

    # Error path only: identify sample differing row_ids cleanly.
    ours = dict(zip(pop_r.tolist(), pop_p.tolist(), strict=True))
    theirs = dict(zip(part_r.tolist(), part_p.tolist(), strict=True))
    differing = sorted(
        row for row in ours.keys() | theirs.keys() if ours.get(row) != theirs.get(row)
    )
    raise DataError(
        message(
            "The partition does not belong to this data.",
            "Its rows and people differ from the population's, so the test set and the "
            "folds would be assigned to the wrong people.",
            "Make the partition with prognos.split on this data. Row ids are only "
            "comparable within one extraction.",
            f"{len(differing)} rows differ, for example row_id {differing[:5]}",
        )
    )


def _prediction_table(
    population: pa.Table,
    positions: NDArray[np.int64],
    risk: NDArray[np.float64],
    *,
    days: Sequence[int] | None = None,
    horizons: Sequence[int] = (),
    grid: Sequence[int] = (),
) -> pa.Table:
    """Return the prediction columns for some rows of the population, with their risk.

    A binary risk is one value per row, in the column ``risk``. A survival risk has one
    column per day of ``days``; it gives the columns ``risk_<horizon>`` for each horizon
    and ``risk_grid_<day>`` for each day of the grid.
    """
    import pyarrow as pa

    columns = ["row_id", "person_id", "index_date", "outcome", "days_at_risk", "age", "sex"]
    for extra in ("race", "ethnicity"):
        if extra in population.column_names:
            columns.append(extra)
    table = population.select(columns).take(pa.array(positions, type=pa.int64()))
    if days is None:
        return table.append_column("risk", pa.array(risk, type=pa.float64()))
    where = {day: j for j, day in enumerate(days)}
    named = [(f"risk_{h}", h) for h in horizons] + [(f"risk_grid_{d}", d) for d in grid]
    for name, day in named:
        table = table.append_column(name, pa.array(risk[:, where[day]], type=pa.float64()))
    return table


def _binary_horizons(problem: Problem) -> tuple[int, ...]:
    """Return the one horizon of a binary model: the length of the time-at-risk, if fixed."""
    window = problem.time_at_risk
    if window.start_anchor != window.end_anchor:
        return ()
    return (window.end - window.start + 1,)


def _scorer(
    metric: str,
    outcome_type: OutcomeType = "binary",
    last_horizon: int | None = None,
    *,
    days: tuple[int, ...] | None = None,
    grid: tuple[int, ...] = (),
) -> Scorer | SurvivalScorer:
    """Return a function that scores out-of-fold risks, higher being better."""
    if outcome_type == "survival":
        return _survival_scorer(metric, last_horizon, days=days, grid=grid)
    if metric in ("auto", "log_loss"):
        return log_likelihood
    if metric == "brier":
        return lambda risk, outcome: -float(np.mean((risk - outcome) ** 2))
    if metric in ("auroc", "auprc"):
        position = BINARY_METRICS.index(metric)

        def area(risk: NDArray[np.float64], outcome: NDArray[np.bool_]) -> float:
            values, _ = BinaryKernel(risk, outcome).metrics()
            return float(values[position])

        return area
    raise SpecError(
        message(
            f"The tuning metric {metric!r} cannot score a binary model.",
            "It is a metric for time-to-event models.",
            "Use 'auto', 'auroc', 'auprc', 'brier' or 'log_loss'.",
            metric,
        )
    )


class _ConcordanceScorer:
    """Survival scorer ranking entries on the last horizon only."""

    _last_horizon_only = True

    def __init__(self, metric: str, last_horizon: int | None) -> None:
        self._metric = metric
        self._last_horizon = last_horizon

    def __call__(
        self,
        risk: NDArray[np.float64],
        outcome: NDArray[np.bool_],
        days_at_risk: NDArray[np.int64],
        group: NDArray[np.int64],
    ) -> float:
        total, rows = 0.0, 0
        for fold in np.unique(group):
            held = group == fold
            horizon = self._last_horizon or int(np.max(days_at_risk[held]))
            kernel = SurvivalKernel(days_at_risk[held], outcome[held], risk[held, -1:], (horizon,))
            value = float(kernel.metrics().values[kernel.names.index((self._metric, None))])
            if math.isfinite(value):
                total += value * int(held.sum())
                rows += int(held.sum())
        return total / rows if rows else float("-inf")


class _IntegratedBrierScorer:
    """Survival scorer maximizing minus the censoring-weighted integrated Brier score."""

    _last_horizon_only = False

    def __init__(
        self,
        last_horizon: int | None,
        days: tuple[int, ...] | None,
        grid: tuple[int, ...],
    ) -> None:
        self._last_horizon = last_horizon
        self._grid = grid
        if days is not None and grid:
            where = {day: j for j, day in enumerate(days)}
            self._grid_cols: tuple[int, ...] | None = tuple(where[d] for d in grid if d in where)
            if len(self._grid_cols) != len(grid):
                self._grid_cols = None
        else:
            self._grid_cols = None

    def __call__(
        self,
        risk: NDArray[np.float64],
        outcome: NDArray[np.bool_],
        days_at_risk: NDArray[np.int64],
        group: NDArray[np.int64],
    ) -> float:
        total, rows = 0.0, 0
        for fold in np.unique(group):
            held = group == fold
            horizon = self._last_horizon or int(np.max(days_at_risk[held]))
            if self._grid_cols is not None and len(self._grid) >= 2:
                kernel = SurvivalKernel(
                    days_at_risk[held],
                    outcome[held],
                    risk[held, -1:],
                    (horizon,),
                    grid_risks=risk[held][:, self._grid_cols],
                    grid=self._grid,
                )
                value = float(
                    kernel.metrics().values[kernel.names.index(("integrated_brier", None))]
                )
            else:
                kernel = SurvivalKernel(
                    days_at_risk[held], outcome[held], risk[held, -1:], (horizon,)
                )
                value = float(kernel.metrics().values[kernel.names.index(("brier", horizon))])
            if math.isfinite(value):
                total += -value * int(held.sum())
                rows += int(held.sum())
        return total / rows if rows else float("-inf")


def _survival_scorer(
    metric: str,
    last_horizon: int | None = None,
    *,
    days: tuple[int, ...] | None = None,
    grid: tuple[int, ...] = (),
) -> SurvivalScorer:
    """Return the cross-validated score of a survival model's out-of-fold risks.

    ``"auto"`` is the cross-validated partial log-likelihood. ``"c_index"`` (Harrell) and
    ``"c_index_uno"`` are the concordance of each fold's held-out rows, ranking on the
    risk by the last horizon and truncated there, averaged over the folds by their
    number of rows. ``"integrated_brier"`` is minus the censoring-weighted integrated
    Brier score across the survival grid, averaged over folds. The folds are scored one
    by one because each fold's model has its own baseline hazard, so risks of different
    folds are not on one scale.
    """
    if metric == "auto":
        return survival_log_likelihood
    if metric in ("c_index", "c_index_uno"):
        return _ConcordanceScorer(metric, last_horizon)
    if metric == "integrated_brier":
        return _IntegratedBrierScorer(last_horizon, days, grid)
    raise SpecError(
        message(
            f"The tuning metric {metric!r} cannot score a survival model.",
            "It is a metric for binary models.",
            "Use 'auto' (the cross-validated partial log-likelihood), 'c_index', "
            "'c_index_uno' or 'integrated_brier'.",
            metric,
        )
    )


def _tuning_table(options: Sequence[Candidate], scores: Sequence[float], selected: int) -> pa.Table:
    """Return one row per candidate: its values as JSON, its score, and whether it won."""
    import pyarrow as pa

    return pa.table(
        {
            "candidate": pa.array(range(len(options)), type=pa.int32()),
            "hyperparameters": [json.dumps(dict(o.values), sort_keys=True) for o in options],
            # A candidate that could not be fitted has no score.
            "score": pa.array([s if math.isfinite(s) else None for s in scores], pa.float64()),
            "selected": [i == selected for i in range(len(options))],
        }
    )
