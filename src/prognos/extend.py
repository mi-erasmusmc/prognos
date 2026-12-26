"""Extension points: add a model, a preprocessing step, a covariate analysis or a metric.

Nothing here is needed to use prognos. To extend it, subclass one base class and
implement the methods it marks as required. An extension that is only used locally needs
no registration. One that must travel in a saved study or model to another site is given
a stable name with `register`, and must be installed at that site.

A model is two classes. An `Estimator` is the specification: a frozen dataclass
of hyperparameters that knows how to fit and how to reload a fitted model. A
`FittedEstimator` is the fitted state: it predicts, and it saves itself. A
preprocessing step is the same pair: a
`PreprocessingStep` and a `FittedStep`. Loading is
always done by the specification, which is stored with the model.

The built-in models, steps and analyses implement the same methods as extensions.
"""

from __future__ import annotations

import dataclasses
import os
from abc import ABC, abstractmethod
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Literal, TypeVar, cast

from prognos._errors import DataError
from prognos._tuning import Search, Tuning
from prognos.covariates import CovariateAnalysis, Window
from prognos.preprocessing import PreprocessingStep

if TYPE_CHECKING:
    import numpy as np
    import pyarrow as pa
    from numpy.typing import NDArray
    from scipy.sparse import csr_array, sparray

    from prognos._engine.events import EventArrays

__all__ = [
    "CovariateAnalysis",
    "DataError",
    "Estimator",
    "ExtractionContext",
    "Features",
    "FittedEstimator",
    "FittedStep",
    "LinearWeights",
    "Metric",
    "OutcomeType",
    "PreparedFit",
    "PreparedFold",
    "PreparedTraining",
    "PreprocessingStep",
    "Search",
    "TrainingData",
    "register",
]

OutcomeType = Literal["binary", "survival"]
"""How a model treats the outcome: yes or no over the time-at-risk, or time-to-event."""

C = TypeVar("C", bound=type)
_T = TypeVar("_T")


class Features:
    """Covariates for a set of cohort entries, after preprocessing, as a model sees them.

    Rows are cohort entries in the order of `row_ids`. Columns are covariates in
    the order of `reference`. At prediction, prognos replays the fitted
    preprocessing, so the columns are the same, in the same order, as at fit: a
    covariate absent from the new data is a column of zeros (or of imputed values).
    """

    __slots__ = ("_data", "_events", "_indices", "_indptr", "_reference", "_row_ids")

    _data: NDArray[np.float32] | NDArray[np.float64]
    _events: EventArrays | None
    _indices: NDArray[np.integer[Any]]
    _indptr: NDArray[np.integer[Any]]
    _reference: pa.Table
    _row_ids: NDArray[np.int64]

    def __repr__(self) -> str:
        return f"Features(n_rows={self.shape[0]}, n_covariates={self.shape[1]})"

    @property
    def n_rows(self) -> int:
        """The number of cohort entries."""
        return int(self._row_ids.size)

    @property
    def shape(self) -> tuple[int, int]:
        """The number of rows and the number of covariates."""
        return (int(self._row_ids.size), int(self._reference.num_rows))

    @property
    def row_ids(self) -> NDArray[np.int64]:
        """The ``row_id`` of each row, in row order."""
        return self._row_ids

    @property
    def reference(self) -> pa.Table:
        """One row per covariate, in column order. See ``CovariateData.reference``."""
        return self._reference

    @property
    def has_events(self) -> bool:
        """Whether these features carry dated events."""
        import numpy as np

        return self._events is not None and bool(np.any(self._events.event_columns))

    def to_csr(self) -> csr_array:
        """Return the covariates as a SciPy CSR array, one row per cohort entry.

        The array shares read-only buffers with the features; copy it to change it.
        """
        from scipy.sparse import csr_array

        matrix = csr_array((self._data, self._indices, self._indptr), shape=self.shape, copy=False)
        matrix.has_sorted_indices = True
        matrix.has_canonical_format = True
        return matrix

    def to_arrow(self) -> pa.Table:
        """Return the covariates in long format.

        Columns: ``row_id``, ``covariate_id``, ``value`` and ``day_offset`` (null for
        covariates without a date). Zeros are not listed, except a stored 0 of a
        covariate whose absence does not mean zero (a measured value of exactly 0).
        """
        import numpy as np
        import pyarrow as pa

        rows = np.repeat(self._row_ids, np.diff(self._indptr))
        ids = self._reference.column("covariate_id").to_numpy(zero_copy_only=False)
        ids_i64 = ids.astype(np.int64)
        keep = self._data != 0
        if "missing_means_zero" in self._reference.column_names:
            means_zero = self._reference.column("missing_means_zero").to_pylist()
            absent_is_missing = np.array([value is False for value in means_zero], dtype=bool)
            keep |= absent_is_missing[self._indices]
        if self._events is None:
            values = self._data[keep]
            return pa.table(
                {
                    "row_id": pa.array(rows[keep], pa.int64()),
                    "covariate_id": pa.array(ids_i64[self._indices[keep]], pa.int64()),
                    "value": pa.array(values, pa.float64()),
                    "day_offset": pa.nulls(values.size, pa.int32()),
                }
            )
        events = self._events
        keep &= ~events.event_columns[self._indices]
        static_rows = rows[keep]
        static_cov_ids = ids_i64[self._indices[keep]]
        static_values = self._data[keep]
        event_rows = np.repeat(self._row_ids, np.diff(events.indptr))
        event_cov_ids = ids_i64[events.indices]
        event_values = events.data
        day_offset = pa.concat_arrays(
            [
                pa.nulls(static_values.size, pa.int32()),
                pa.array(events.day_offsets, pa.int32()),
            ]
        )
        return pa.table(
            {
                "row_id": pa.array(np.concatenate([static_rows, event_rows]), pa.int64()),
                "covariate_id": pa.array(
                    np.concatenate([static_cov_ids, event_cov_ids]), pa.int64()
                ),
                "value": pa.array(np.concatenate([static_values, event_values]), pa.float64()),
                "day_offset": day_offset,
            }
        )

    def __arrow_c_stream__(self, requested_schema: object = None) -> object:
        """Export the long-format features via the Arrow C Stream PyCapsule interface."""
        return self.to_arrow().__arrow_c_stream__(cast("Any", requested_schema))

    def with_matrix(
        self,
        matrix: sparray,
        *,
        reference: pa.Table | None = None,
    ) -> Features:
        """Return new features with ``matrix`` while preserving ``row_ids`` and dated events.

        Preprocessing steps that transform values without changing which rows or columns
        exist (such as clipping or scaling) should use this helper instead of
        `from_csr` so that cohort row identities and dated events are preserved
        automatically.

        Args:
            matrix: A 2D SciPy sparse array with the same number of rows as ``self``.
            reference: Optional replacement covariate reference when columns were added,
                removed, or reordered. Defaults to ``self.reference``. If ``reference``
                changes the number of columns, dated events are dropped unless kept
                explicitly via `from_csr`.

        Returns:
            New `Features` sharing ``self.row_ids`` and (when column count is
            unchanged) dated events.
        """
        ref = self._reference if reference is None else reference
        keep_events = (
            self._events
            if (self._events is not None and ref.num_rows == self._reference.num_rows)
            else None
        )
        return type(self).from_csr(
            matrix,
            ref,
            row_ids=self._row_ids,
            events=keep_events,
        )

    @classmethod
    def from_csr(
        cls,
        matrix: sparray,
        reference: pa.Table,
        *,
        row_ids: Sequence[int] | NDArray[np.integer[Any]] | None = None,
        events: EventArrays | None = None,
    ) -> Features:
        """Build features from a CSR array, for example in a preprocessing step.

        Args:
            matrix: One row per cohort entry and one column per row of ``reference``.
            reference: One row per covariate, with the columns of
                ``CovariateData.reference``.
            row_ids: The ``row_id`` of each matrix row. When omitted, rows are numbered
                ``0`` to ``n - 1``. Preprocessing steps should pass ``features.row_ids``
                to preserve cohort row identities.
            events: Optional dated event arrays aligned with ``matrix`` rows and columns.

        Returns:
            The features. Dated events are kept when ``events`` is passed.

        Raises:
            DataError: If the shapes of ``matrix``, ``reference``, ``row_ids`` and
                ``events`` do not agree.

        Note:
            A class method cannot see the input features, so when ``row_ids`` is
            ``None`` the rows are numbered ``0`` to ``n - 1``. Steps pass the input's
            row ids explicitly.
        """
        import numpy as np
        from scipy.sparse import csr_array, issparse

        from prognos._errors import DataError, message

        if not issparse(matrix):
            raise DataError(
                message(
                    "Features need a SciPy sparse array.",
                    "Covariates are kept sparse so that zeros cost nothing.",
                    "Pass a scipy.sparse.csr_array.",
                    type(matrix).__name__,
                )
            )
        cls._check_reference(reference)
        shape = getattr(matrix, "shape", ())
        if not isinstance(shape, tuple) or len(shape) != 2:
            raise DataError(
                message(
                    "Features need a two-dimensional SciPy sparse array.",
                    "Rows are cohort entries and columns are covariates.",
                    "Pass a 2D sparse array of shape (n_rows, n_covariates).",
                    shape,
                )
            )
        n_rows, n_cols = int(shape[0]), int(shape[1])
        if n_cols != reference.num_rows:
            raise DataError(
                message(
                    "The matrix and the reference have different numbers of covariates.",
                    "Each column of the matrix is described by one row of the reference.",
                    "Pass one reference row per matrix column, in column order.",
                    (n_cols, reference.num_rows),
                )
            )
        ids = np.arange(n_rows, dtype=np.int64) if row_ids is None else np.asarray(row_ids)
        if ids.shape != (n_rows,):
            raise DataError(
                message(
                    "The matrix and row_ids have different numbers of rows.",
                    "Each matrix row is one cohort entry, named by its row_id.",
                    "Pass one row_id per matrix row, in row order.",
                    (n_rows, ids.shape),
                )
            )
        if events is not None and (events.n_rows != n_rows or events.n_cols != n_cols):
            raise DataError(
                message(
                    "The dated events do not match the matrix shape.",
                    f"Expected ({n_rows}, {n_cols}), got ({events.n_rows}, {events.n_cols}).",
                    "Pass EventArrays aligned with the matrix rows and columns, or None.",
                    ((n_rows, n_cols), (events.n_rows, events.n_cols)),
                )
            )
        raw_mat: Any = matrix
        shared = getattr(raw_mat, "format", None) == "csr" and not any(
            a.flags.writeable for a in (raw_mat.data, raw_mat.indices, raw_mat.indptr)
        )
        csr: Any = (
            raw_mat
            if shared
            else csr_array(
                (raw_mat.data.copy(), raw_mat.indices.copy(), raw_mat.indptr.copy()),
                shape=(n_rows, n_cols),
                dtype=np.float64,
            )
            if getattr(raw_mat, "format", None) == "csr"
            else csr_array(raw_mat, dtype=np.float64, copy=True)
        )
        if csr.dtype != np.float64:
            csr = csr.astype(np.float64)
        if not csr.has_canonical_format:
            csr = csr.copy()
            csr.sum_duplicates()
        return cls._create(
            np.asarray(csr.data, dtype=np.float64),
            csr.indices,
            csr.indptr,
            reference,
            ids.astype(np.int64),
            events=events,
        )

    @classmethod
    def _from_canonical_csr(
        cls,
        matrix: csr_array,
        reference: pa.Table,
        *,
        row_ids: NDArray[np.int64],
        events: EventArrays | None = None,
    ) -> Features:
        """Internal wrapper keeping pre-canonical ``float32`` or ``float64`` CSR buffers."""
        import numpy as np
        from scipy.sparse import csr_array

        if (
            isinstance(matrix, csr_array)
            and matrix.has_canonical_format
            and matrix.data.dtype in (np.float32, np.float64)
            and matrix.shape == (int(row_ids.size), int(reference.num_rows))
        ):
            return cls._create(
                matrix.data,
                matrix.indices,
                matrix.indptr,
                reference,
                np.asarray(row_ids, dtype=np.int64),
                events=events,
            )
        return cls.from_csr(matrix, reference, row_ids=row_ids, events=events)

    @classmethod
    def _empty(
        cls,
        reference: pa.Table,
        *,
        row_ids: NDArray[np.int64] | None = None,
    ) -> Features:
        """Build an all-zero Features container directly from canonical empty CSR buffers."""
        import numpy as np

        ids = (
            np.empty(0, dtype=np.int64) if row_ids is None else np.asarray(row_ids, dtype=np.int64)
        )
        return cls._create(
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=np.int32),
            np.zeros(ids.size + 1, dtype=np.int32),
            reference,
            ids,
        )

    @classmethod
    def _create(
        cls,
        data: NDArray[np.float32] | NDArray[np.float64],
        indices: NDArray[np.integer[Any]],
        indptr: NDArray[np.integer[Any]],
        reference: pa.Table,
        row_ids: NDArray[np.int64],
        *,
        events: EventArrays | None = None,
    ) -> Features:
        """Wrap canonical CSR arrays without checking them; the arrays become read-only."""
        n_rows = int(row_ids.size)
        n_cols = int(reference.num_rows)
        if events is not None and (events.n_rows != n_rows or events.n_cols != n_cols):
            from prognos._errors import DataError, message

            raise DataError(
                message(
                    "The dated events do not match the feature dimensions.",
                    f"Expected ({n_rows}, {n_cols}), got ({events.n_rows}, {events.n_cols}).",
                    "Pass EventArrays aligned with the feature rows and columns, or None.",
                    ((n_rows, n_cols), (events.n_rows, events.n_cols)),
                )
            )
        features = cls.__new__(cls)
        for name, array in (
            ("_data", data),
            ("_indices", indices),
            ("_indptr", indptr),
            ("_row_ids", row_ids),
        ):
            array.flags.writeable = False
            object.__setattr__(features, name, array)
        object.__setattr__(features, "_reference", reference)
        object.__setattr__(features, "_events", events)
        return features

    @classmethod
    def from_arrow(
        cls,
        table: pa.Table,
        reference: pa.Table,
        *,
        row_ids: Sequence[int] | NDArray[np.integer[Any]] | None = None,
    ) -> Features:
        """Build features from a long-format table.

        Args:
            table: The columns of `to_arrow`.
            reference: One row per covariate. Every ``covariate_id`` in ``table`` must
                appear in it.
            row_ids: Optional ordered cohort ``row_id`` values for every row. Pass
                ``row_ids`` (for example ``features.row_ids``) to preserve rows that have
                zero non-zero covariates; when omitted, only ``row_id`` values appearing
                in ``table`` are included.

        Returns:
            The features, with rows in ascending ``row_id`` order (or ``row_ids`` order
            when supplied).

        Raises:
            DataError: If a column is missing, a covariate is not in ``reference``, or
                ``table`` refers to a ``row_id`` not in ``row_ids``.
        """
        import numpy as np
        import pyarrow.compute as pc

        from prognos._engine.csr import csr_from_table
        from prognos._engine.events import events_from_table
        from prognos._errors import DataError, message

        cls._check_reference(reference)
        missing = [c for c in ("row_id", "covariate_id", "value") if c not in table.column_names]
        if missing:
            raise DataError(
                message(
                    f"The covariate table lacks the columns {missing}.",
                    "Features are built from row_id, covariate_id and value.",
                    "Pass a table with the columns of Features.to_arrow.",
                    table.column_names,
                )
            )
        reference_ids = reference.column("covariate_id")
        unknown = pc.filter(
            table.column("covariate_id"),
            pc.invert(pc.is_in(table.column("covariate_id"), value_set=reference_ids)),
        )
        if len(unknown):
            raise DataError(
                message(
                    "The covariate table has covariates that are not in the reference.",
                    "Every column of the features must be described by the reference.",
                    "Add the covariates to the reference, or drop them from the table.",
                    unknown.to_pylist()[0],
                )
            )
        if row_ids is None:
            resolved_row_ids = np.unique(
                table.column("row_id").to_numpy(zero_copy_only=False)
            ).astype(np.int64)
        else:
            resolved_row_ids = np.asarray(row_ids, dtype=np.int64)
            if resolved_row_ids.ndim != 1:
                raise DataError(
                    message(
                        "row_ids must be a 1D sequence of integer row ids.",
                        "Each entry names one row of the resulting feature matrix.",
                        "Pass a 1D array or list of unique row_ids.",
                        resolved_row_ids.shape,
                    )
                )
            if np.unique(resolved_row_ids).size != resolved_row_ids.size:
                raise DataError(
                    message(
                        "row_ids contains duplicates.",
                        "Each row_id can appear at most once.",
                        "Pass unique row_ids.",
                        int(resolved_row_ids.size - np.unique(resolved_row_ids).size),
                    )
                )
        cov_ids = reference_ids.to_numpy(zero_copy_only=False).astype(np.int64)
        binary = None
        if "is_binary" in reference.column_names:
            flags = reference.column("is_binary").to_pylist()
            binary = np.array([bool(f) for f in flags], dtype=np.bool_)
        matrix = csr_from_table(
            table,
            row_ids=resolved_row_ids,
            covariate_ids=cov_ids,
            binary=binary,
        )
        events = events_from_table(table, row_ids=resolved_row_ids, covariate_ids=cov_ids)
        return cls._create(
            matrix.data, matrix.indices, matrix.indptr, reference, resolved_row_ids, events=events
        )

    @staticmethod
    def _check_reference(reference: pa.Table) -> None:
        """Raise DataError unless ``reference`` has a ``covariate_id`` column."""
        from prognos._errors import DataError, message

        if "covariate_id" not in reference.column_names:
            raise DataError(
                message(
                    "The covariate reference has no covariate_id column.",
                    "Each column of the features is identified by its covariate_id.",
                    "Pass a reference with the columns of CovariateData.reference.",
                    reference.column_names,
                )
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class TrainingData:
    """What an estimator is given to fit.

    Attributes:
        features: The covariates of the rows to fit on.
        outcome: True where the outcome occurred in the time-at-risk.
        days_at_risk: Days at risk until the outcome or the end of follow-up, whichever
            came first, counted from the first day at risk, which is day 1. Survival
            models use it; binary models ignore it.
        validation: Rows set aside from the training rows, by person, for early
            stopping. Set only during the search, and only when the estimator's
            ``validation_fraction`` is above zero; they are never part of the fold or
            test set that is scored afterwards. ``None`` for the final fit, which uses
            all training rows and the median best number of rounds or epochs found in
            the search.
        seed: The seed to use for anything random.
        threads: The number of threads the estimator may use.
        outcome_type: ``"binary"`` or ``"survival"``, indicating how outcome-aware
            preprocessing steps (such as `ScreenedInteractions`) should model ``outcome``
            and ``days_at_risk``. Defaults to ``"binary"``.
        person_ids: Optional person id aligned with each training row so estimators that
            perform internal bagging or nested early stopping keep all rows of one person
            together.
    """

    features: Features
    outcome: NDArray[np.bool_]
    days_at_risk: NDArray[np.int64]
    validation: TrainingData | None
    seed: int
    threads: int
    outcome_type: OutcomeType = "binary"
    person_ids: NDArray[np.int64] | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class LinearWeights:
    """Linear predictor representation returned by `FittedEstimator.linear_weights`.

    Enables zero-copy affine scoring on raw `PreparedTestSet` matrices and streaming
    Parquet prediction for linear models. For binary models, the linear predictor ``eta``
    is converted to probabilities via the logistic link ``1 / (1 + exp(-eta))``; only
    return `LinearWeights` if your estimator uses the logistic link.

    Attributes:
        intercept: Scalar intercept (``None`` for proportional-hazards survival models).
        covariate_ids: 1D ``int64`` array of active covariate ids.
        coefficients: 1D ``float64`` array of weights aligned with ``covariate_ids``.
    """

    intercept: float | None
    covariate_ids: NDArray[np.int64]
    coefficients: NDArray[np.float64]


@dataclass(frozen=True, slots=True, kw_only=True)
class PreparedFold:
    """One pre-sliced, preprocessed cross-validation fold exposed to custom estimators.

    Attributes:
        fold_index: Zero-based index of this fold.
        train: Preprocessed training rows for this fold.
        train_person_ids: Person id for each row of ``train`` (for person-grouped early
            stopping).
        held_out: Preprocessed held-out validation features for this fold.
        held_out_outcome: Outcome vector aligned with ``held_out``.
        held_out_days_at_risk: Days at risk aligned with ``held_out``.
        held_out_indices: Positional indices into ``PreparedTraining.full_train`` for
            assembling aligned out-of-fold predictions.
        fitted_steps: Preprocessing steps fitted strictly on this fold's training rows.
    """

    fold_index: int
    train: TrainingData
    train_person_ids: NDArray[np.int64]
    held_out: Features
    held_out_outcome: NDArray[np.bool_]
    held_out_days_at_risk: NDArray[np.int64]
    held_out_indices: NDArray[np.int64]
    fitted_steps: tuple[FittedStep, ...]
    _cache: dict[Hashable, Any] = field(default_factory=dict, repr=False, compare=False)
    _val_splitter: Callable[[float, int], TrainingData] | None = field(
        default=None, repr=False, compare=False
    )

    def validation_split(self, fraction: float, seed: int) -> TrainingData:
        """Return a cached person-grouped early-stopping split of ``self.train``."""
        if self._val_splitter is None:
            return self.train
        key = ("__validation_split__", float(fraction), int(seed))
        if key not in self._cache:
            self._cache[key] = self._val_splitter(fraction, seed)
        result: TrainingData = self._cache[key]
        return result

    def cached(self, key: Hashable, factory: Callable[[PreparedFold], _T]) -> _T:
        """Compute once for this fold and memoize until the parent `PreparedSplit` closes.

        ``factory`` must be a pure function of this fold so results stay order-independent.
        """
        if key not in self._cache:
            self._cache[key] = factory(self)
        result: _T = self._cache[key]
        return result


@dataclass(frozen=True, slots=True, kw_only=True)
class PreparedTraining:
    """Training-only prepared folds and full training set passed to `Estimator.fit_prepared`.

    Never exposes held-out test rows or test outcomes, preserving the training/test
    firewall.

    Attributes:
        folds: Preprocessed cross-validation folds (empty when fitting without CV).
        full_train: Preprocessed full training set.
        full_fitted_steps: Preprocessing steps fitted on all training rows.
        preprocessing: Ordered preprocessing step specifications used.
        seed: Preprocessing seed used to prepare these folds.
    """

    folds: tuple[PreparedFold, ...]
    full_train: TrainingData
    full_fitted_steps: tuple[FittedStep, ...]
    preprocessing: tuple[PreprocessingStep, ...]
    seed: int
    _cache: dict[Hashable, Any] = field(default_factory=dict, repr=False, compare=False)
    _cyclops_loader: Callable[[int | None, Literal["lr", "cox"]], Any] | None = field(
        default=None, repr=False, compare=False
    )

    def cached(self, key: Hashable, factory: Callable[[PreparedTraining], _T]) -> _T:
        """Compute once for this prepared unit and memoize until the `PreparedSplit` closes.

        ``factory`` must be a pure function of ``self`` so results do not depend on which
        estimators ran earlier.
        """
        if key not in self._cache:
            self._cache[key] = factory(self)
        result: _T = self._cache[key]
        return result

    def cyclops_data(
        self,
        fold_index: int | None = None,
        *,
        model: Literal["lr", "cox"] = "lr",
    ) -> Any:  # noqa: ANN401
        """Return a shared, read-only ``CyclopsData`` handle for a fold or full training.

        Pass ``fold_index=None`` for the full training set, or ``0..K-1`` for fold ``k``.
        Warm-start solutions are never shared across estimators.
        """
        if self._cyclops_loader is None:
            raise DataError("CyclopsData sharing is not available on this PreparedTraining handle.")
        return self._cyclops_loader(fold_index, model)


@dataclass(frozen=True, slots=True, kw_only=True)
class PreparedFit:
    """Result returned by `Estimator.fit_prepared`.

    Attributes:
        fitted_estimator: Final fitted state trained on all training rows.
        selected_estimator: Concrete estimator specification with selected hyperparameters
            (defaults to ``self`` when ``None``).
        oof_risk: Optional out-of-fold predicted risk array aligned with
            ``PreparedTraining.full_train`` (shape ``(n_train,)`` for binary or
            ``(n_train, len(cv_days))`` for survival).
        tuning_candidates: Optional sequence of hyperparameter dicts evaluated during CV.
        tuning_scores: Optional CV scores aligned with ``tuning_candidates`` (higher is
            better).
        selected_index: Index of the winning candidate in ``tuning_candidates``.
    """

    fitted_estimator: FittedEstimator
    selected_estimator: Estimator | None = None
    oof_risk: NDArray[np.float64] | None = None
    tuning_candidates: Sequence[Mapping[str, Any]] = ()
    tuning_scores: Sequence[float] = ()
    selected_index: int = 0


class FittedEstimator(ABC):
    """The fitted state of a model family: what predicts and what is saved."""

    @abstractmethod
    def predict_risk(
        self, features: Features, *, horizons: Sequence[int] | None = None
    ) -> NDArray[np.float64]:
        """Return the predicted risk for each row.

        Args:
            features: The rows to predict for.
            horizons: For survival models, the horizons at which to give the risk, in
                days at risk counted from the first day at risk. Binary models ignore it.

        Returns:
            For binary models, an array of shape ``(n_rows,)`` with the probability of
            the outcome in the time-at-risk. For survival models, an array of shape
            ``(n_rows, len(horizons))`` with the probability of the outcome by each
            horizon; it must not decrease along a row.
        """

    def save(self, directory: str | os.PathLike[str]) -> None:
        """Write the fitted state to a directory, using data formats only.

        Use JSON, the model library's own portable format, or safetensors. Never pickle.
        The estimator's `Estimator.load_fitted` reads it back. A model whose
        fitted estimator does not implement this can be used, but not saved.

        Args:
            directory: An empty directory to write into.

        Raises:
            NotImplementedError: If this model family cannot be saved.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement save(), so this model cannot be "
            "saved. Implement FittedEstimator.save and Estimator.load_fitted to save it."
        )

    @property
    def best_rounds(self) -> int | None:
        """Best number of boosting rounds or training epochs found by early stopping, if any.

        When an estimator sets ``validation_fraction > 0`` and its fitted state returns a
        positive integer here during cross-validation, ``fit()`` passes the median across
        folds to `Estimator.with_rounds` for the final refit on all training rows.
        """
        return None

    def importance(self) -> Mapping[int, float] | None:
        """Return a score per ``covariate_id``, or ``None`` if the model has none.

        For linear models this is the coefficient.
        """
        return None

    def linear_weights(self) -> LinearWeights | None:
        """Return linear weights for zero-copy logistic-link fast scoring, or ``None``."""
        return None


@dataclass(frozen=True, slots=True, kw_only=True)
class Estimator:
    """Base class of every model specification.

    Subclass it as a frozen dataclass whose fields are the hyperparameters, set
    ``outcome_type``, and implement `fit` and, to save models, `load_fitted`.

    Attributes:
        outcome_type: ``"binary"`` or ``"survival"``.
        validation_fraction: Share of training rows, by person, set aside for early
            stopping during the search. Zero means none.
        parallel_folds: Set to ``True`` when this estimator is thread-safe and benefits
            from fitting cross-validation folds concurrently.

    Example:
        >>> from dataclasses import dataclass
        >>> from prognos.extend import Estimator, FittedEstimator, TrainingData
        >>> @dataclass(frozen=True, slots=True, kw_only=True)
        ... class MyModel(Estimator):
        ...     strength: float = 1.0
        ...     def fit(self, training: TrainingData) -> FittedEstimator:
        ...         raise NotImplementedError
    """

    outcome_type: ClassVar[OutcomeType] = "binary"
    validation_fraction: ClassVar[float] = 0.0
    parallel_folds: ClassVar[bool] = False
    _parallel_folds: ClassVar[bool] = False
    _adaptive_variance_search: ClassVar[bool] = False

    def fit(self, training: TrainingData) -> FittedEstimator:
        """Fit the model on the given rows and return its fitted state.

        prognos calls this once per fold and candidate, and once for the final model.
        The hyperparameters on ``self`` are single values by then, never searches.

        Args:
            training: The rows to fit on.

        Returns:
            The fitted state.

        Raises:
            NotImplementedError: If this estimator does not implement `fit()`.
        """
        raise NotImplementedError(_not_built(self, "fitted", "fit"))

    def load_fitted(self, directory: str | os.PathLike[str]) -> FittedEstimator:
        """Read fitted state written by `FittedEstimator.save`.

        prognos calls this on the specification stored with a saved model.

        Args:
            directory: The directory the fitted state was written to.

        Returns:
            The fitted state.

        Raises:
            NotImplementedError: If this estimator cannot load a fitted model.
        """
        raise NotImplementedError(_not_built(self, "loaded", "load_fitted"))

    def default_preprocessing(self) -> Sequence[PreprocessingStep]:
        """Return the preprocessing used when the caller does not give any.

        The default is none. Passing ``preprocessing`` to ``fit`` or ``develop``
        replaces this list.
        """
        return ()

    def search_space(self) -> dict[str, Search[Any]]:
        """Return the ``Search`` fields on this specification for hyperparameter tuning."""
        return {
            f.name: getattr(self, f.name)
            for f in dataclasses.fields(self)
            if isinstance(getattr(self, f.name), Search)
        }

    def apply_params(self, values: Mapping[str, Any]) -> Estimator:
        """Return a copy of this estimator with the searched parameters instantiated."""
        return dataclasses.replace(self, **values)

    def _search_space(self) -> dict[str, Search[Any]]:
        """Deprecated private alias for `search_space`."""
        return self.search_space()

    def _apply_params(self, values: Mapping[str, Any]) -> Estimator:
        """Deprecated private alias for `apply_params`."""
        return self.apply_params(values)

    def with_rounds(self, rounds: int) -> Estimator:
        """Return a copy of this estimator capped at ``rounds`` iterations or epochs.

        Called by ``fit()`` when early stopping during cross-validation reports
        `FittedEstimator.best_rounds` (with ``validation_fraction > 0``). Override
        this alongside `FittedEstimator.best_rounds` to support early-stopped final
        refitting.
        """
        return self

    def _with_rounds(self, rounds: int) -> Estimator:
        """Deprecated private alias for `with_rounds`."""
        return self.with_rounds(rounds)

    def fit_prepared(
        self,
        prepared: PreparedTraining,
        *,
        tuning: Tuning,
        horizons: Sequence[int] | None,
        seed: int,
        threads: int,
    ) -> PreparedFit | None:
        """Optional hook to fit directly from pre-sliced, preprocessed CV folds.

        Return ``None`` (the default) to let ``prognos.fit`` run its standard
        cross-validation and refit loop over ``prepared.folds`` and ``prepared.full_train``.
        Override this for custom estimators that compute cross-fold statistics or custom
        outer regularization paths.
        """
        return None


class FittedStep(ABC):
    """The fitted state of a preprocessing step."""

    @abstractmethod
    def transform(self, features: Features) -> Features:
        """Apply the step to any rows, using only what was learned in training."""

    @abstractmethod
    def state(self) -> Mapping[str, Any]:
        """Return the learned parameters as JSON-compatible values, for the model file.

        The step's `PreprocessingStep.load_fitted` rebuilds the fitted step from
        it.
        """


def _not_built(estimator: object, done: str, method: str) -> str:
    """Return why an estimator cannot be fitted or loaded, and what to do instead."""
    name = type(estimator).__name__
    return (
        f"{name} does not implement {method}(), so it cannot be {done}. Write "
        f"{name}.{method} (see prognos.extend.Estimator)."
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class ExtractionContext:
    """What a covariate analysis needs to write its SQL.

    A query refers to the cohort table by the alias ``c``; `in_window` and
    `overlaps_window` write conditions against ``c.index_date``.

    Attributes:
        dialect: The SQL dialect to write for.
        cdm_schema: The schema that holds the CDM tables.
        cohort_table: The qualified name of a table with ``row_id``, ``person_id`` and
            ``index_date`` for the entries to extract.
        generated_cohorts: The qualified name of the table that holds generated cohorts
            (``cohort_definition_id``, ``subject_id``, ``cohort_start_date``,
            ``cohort_end_date``), or ``None`` when there is none. Analyses that use
            other cohorts as covariates read it.
        cohort_rows: Approximate or exact number of rows in ``cohort_table``, when known.
            Used by dialect-specific optimizations such as bounded broadcast join hints
            on Databricks.
    """

    dialect: str
    cdm_schema: str
    cohort_table: str
    generated_cohorts: str | None = None
    cohort_rows: int | None = None

    def in_window(self, date_column: str, window: Window) -> str:
        """Return a SQL condition: the date lies in the window around the index date.

        Args:
            date_column: A qualified date column, such as
                ``"condition_occurrence.condition_start_date"``.
            window: The window. Both ends are included.

        Returns:
            A condition in this context's dialect that refers to ``c.index_date``.
        """
        from prognos._db.covariates import in_window
        from prognos._db.dialect import dialect_for

        return in_window(dialect_for(self.dialect), date_column, window)

    def overlaps_window(self, start_column: str, end_column: str, window: Window) -> str:
        """Return a SQL condition: the period from start to end overlaps the window.

        Use it for eras and other records with a start and an end date.

        Args:
            start_column: A qualified start date column.
            end_column: A qualified end date column.
            window: The window. Both ends are included.

        Returns:
            A condition in this context's dialect.
        """
        from prognos._db.covariates import overlaps_window
        from prognos._db.dialect import dialect_for

        return overlaps_window(dialect_for(self.dialect), start_column, end_column, window)

    def cdm_table(self, name: str) -> str:
        """Return a dialect-qualified OMOP CDM table name in ``self.cdm_schema``.

        Args:
            name: Unqualified OMOP CDM table name, such as ``"visit_occurrence"``.

        Returns:
            The properly quoted and schema-qualified table reference for ``self.dialect``.
        """
        from prognos._db.dialect import dialect_for

        return dialect_for(self.dialect).qualify(self.cdm_schema, name)

    def cast_float(self, expr: str) -> str:
        """Return a SQL expression casting ``expr`` to floating-point in ``self.dialect``.

        Use this for numeric ``value`` expressions in custom ``build_sql`` queries so
        drivers that return ``NUMERIC`` as text still emit floating-point values.

        Args:
            expr: A SQL expression, such as ``"COUNT(*)"`` or ``"1"``.

        Returns:
            A dialect-appropriate floating-point cast expression.
        """
        from prognos._db.dialect import dialect_for

        return dialect_for(self.dialect).cast(expr, "real")


def _metric_instance_state(obj: object) -> tuple[tuple[str, object], ...]:
    """Return sorted instance attributes of a non-dataclass Metric, if any."""
    items: dict[str, object] = {}
    inst_dict = getattr(obj, "__dict__", None)
    if isinstance(inst_dict, Mapping):
        items.update(inst_dict)
    for base in type(obj).__mro__:
        slots = base.__dict__.get("__slots__", ())
        slot_names = (slots,) if isinstance(slots, str) else slots
        prefix = base.__name__.lstrip("_")
        for slot in slot_names:
            if slot in ("__dict__", "__weakref__"):
                continue
            attr = (
                f"_{prefix}{slot}"
                if prefix and slot.startswith("__") and not slot.endswith("__")
                else slot
            )
            if hasattr(obj, attr):
                items[attr] = getattr(obj, attr)
    return tuple(sorted(items.items()))


class Metric(ABC):
    """A performance metric computed from predictions.

    Pass instances as ``extra_metrics`` to ``evaluate``, ``develop``, ``validate`` or an
    ``Analysis``. Stateless subclasses need no ``@dataclass`` decorator and compare equal
    by type. Subclasses that store parameters must be decorated with
    ``@dataclass(frozen=True, slots=True, kw_only=True)`` so their parameters are saved
    and included in specification hashes.
    """

    name: ClassVar[str]
    outcome_type: ClassVar[OutcomeType]
    per_horizon: ClassVar[bool] = True
    """For survival metrics, whether `compute` is called once per horizon (default
    ``True``) or once overall with ``horizon=None`` and the last horizon's risks
    (``False``)."""

    def __eq__(self, other: object) -> bool:
        if dataclasses.is_dataclass(type(self)):
            return NotImplemented
        if type(self) is not type(other):
            return NotImplemented
        return _metric_instance_state(self) == _metric_instance_state(other)

    def __hash__(self) -> int:
        if dataclasses.is_dataclass(type(self)):
            return object.__hash__(self)
        return hash((type(self), _metric_instance_state(self)))

    def __repr__(self) -> str:
        if dataclasses.is_dataclass(type(self)):
            return object.__repr__(self)
        state = _metric_instance_state(self)
        args = ", ".join(f"{k}={v!r}" for k, v in state)
        return f"{type(self).__name__}({args})"

    @abstractmethod
    def compute(
        self,
        risk: NDArray[np.float64],
        outcome: NDArray[np.bool_],
        days_at_risk: NDArray[np.int64],
        *,
        horizon: int | None = None,
    ) -> float:
        """Return the metric for these rows.

        For survival models prognos calls this once per horizon.

        Args:
            risk: The predicted risk, shape ``(n,)``. For survival models, the risk by
                ``horizon``.
            outcome: True where the outcome occurred in the time-at-risk.
            days_at_risk: Days at risk until the outcome or the end of follow-up,
                counted from the first day at risk, which is day 1.
            horizon: For survival models, the horizon of ``risk``. ``None`` for binary
                models.

        Returns:
            The value of the metric.

        Raises:
            DataError: If the metric is undefined for these rows. The evaluation then
                records the metric as missing, with the message as the reason.
        """


def register(name: str) -> Callable[[C], C]:
    """Give an extension class a stable name so it can be saved and loaded.

    Put the decorator above ``@dataclass``, so that it registers the finished class.

    Args:
        name: A name that will not change, in the form ``"package.Thing"``.

    Returns:
        A class decorator that returns the class unchanged.

    Raises:
        SpecError: If the name is already taken by another class.

    Example:
        >>> from dataclasses import dataclass
        >>> from prognos.extend import Estimator, register
        >>> @register("mylab.MyModel")  # doctest: +SKIP
        ... @dataclass(frozen=True, slots=True, kw_only=True)
        ... class MyModel(Estimator): ...
    """
    from prognos import _codec

    def decorate(cls: C) -> C:
        _codec.register(name, cls)
        return cls

    return decorate
