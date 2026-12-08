"""Preprocessing steps that are fitted on training data and travel with the model.

A step is a specification. It is fitted inside each cross-validation fold and again on
the whole training set; the fitted parameters are stored in the model and replayed at
prediction. Steps run in the order given.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from prognos._errors import SpecError, message
from prognos._tuning import Search

if TYPE_CHECKING:
    from prognos.extend import FittedStep, TrainingData

__all__ = [
    "Impute",
    "LogTransform",
    "Normalize",
    "PreprocessingStep",
    "RemoveRareCovariates",
    "RemoveRedundantCovariates",
]


@dataclass(frozen=True, slots=True, kw_only=True)
class PreprocessingStep:
    """Base class of every preprocessing step.

    To add a step, subclass this as a frozen dataclass, implement `fit` and
    `load_fitted`, and register it with `prognos.extend.register`.
    """

    def fit(self, training: TrainingData) -> FittedStep:
        """Learn the step's parameters from training rows only.

        prognos calls this inside every cross-validation fold and once on the whole
        training set. The built-in steps implement the same method.

        Args:
            training: The training rows of one fold, or of the whole training set.

        Returns:
            The fitted step.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement fit(), so it cannot be fitted. "
            f"Implement {type(self).__name__}.fit(training) (see prognos.extend.PreprocessingStep)."
        )

    def load_fitted(self, state: Mapping[str, Any]) -> FittedStep:
        """Rebuild a fitted step from the state its `FittedStep.state` returned.

        prognos calls this when a saved model is loaded, on the specification stored
        with the model.

        Args:
            state: The JSON-compatible state written when the model was saved.

        Returns:
            The fitted step, ready to transform new rows.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement load_fitted(), so it cannot be loaded. "
            f"Implement {type(self).__name__}.load_fitted(state) "
            "(see prognos.extend.PreprocessingStep)."
        )

    def search_space(self) -> dict[str, Search[Any]]:
        """Return any ``Search`` fields on this preprocessing specification."""
        return {
            f.name: getattr(self, f.name)
            for f in dataclasses.fields(self)
            if isinstance(getattr(self, f.name), Search)
        }

    def apply_params(self, values: Mapping[str, Any]) -> PreprocessingStep:
        """Return a copy of this step with ``values`` applied to its fields."""
        return dataclasses.replace(self, **values)


@dataclass(frozen=True, slots=True, init=False)
class RemoveRareCovariates(PreprocessingStep):
    """Drop covariates that are non-zero for too few people in the training data.

    Args:
        min_fraction: A covariate is kept if at least this share of training entries
            have a non-zero value. Defaults to ``0.001`` when ``min_count`` is omitted,
            and to ``0.0`` when ``min_count`` is given without an explicit ``min_fraction``.
        min_count: Optional minimum number of training entries (>= 1) that must have the
            covariate (for example ``RemoveRareCovariates(min_count=10)`` to drop features
            seen in fewer than 10 patients). When both ``min_fraction`` and ``min_count``
            are set, a covariate must meet both thresholds.
    """

    min_fraction: float = 0.001
    min_count: int | None = field(default=None, metadata={"omit_if_default": True})

    def __init__(
        self,
        min_fraction: float | None = None,
        min_count: int | None = None,
    ) -> None:
        if min_count is not None and (
            isinstance(min_count, bool) or not isinstance(min_count, int) or min_count < 1
        ):
            raise SpecError(
                message(
                    "min_count must be a positive whole number or None.",
                    "It is the minimum number of training entries that must have a covariate "
                    "for it to be kept.",
                    "Pass an integer >= 1 (such as 10), or None.",
                    min_count,
                )
            )
        resolved_fraction: object
        if min_fraction is None:
            resolved_fraction = 0.0 if min_count is not None else 0.001
        else:
            resolved_fraction = min_fraction
        if (
            isinstance(resolved_fraction, bool)
            or not isinstance(resolved_fraction, int | float)
            or not 0 <= resolved_fraction <= 1
        ):
            raise SpecError(
                message(
                    "min_fraction must be a number from 0 to 1.",
                    "It is the share of training entries that must have a covariate for it "
                    "to be kept.",
                    "Pass, for example, 0.001.",
                    resolved_fraction,
                )
            )
        object.__setattr__(self, "min_fraction", float(resolved_fraction))
        object.__setattr__(self, "min_count", min_count)

    def threshold(self, n_rows: int) -> float:
        """Return the minimum present-row count needed to keep a covariate."""
        frac = float(self.min_fraction) * n_rows
        return max(frac, float(self.min_count)) if self.min_count is not None else frac

    def fit(self, training: TrainingData) -> FittedStep:
        """Learn which covariates are too rare in the training rows. See the base class."""
        from prognos._backends.steps import fit_remove_rare

        return fit_remove_rare(
            training.features, float(self.min_fraction), min_count=self.min_count
        )

    def load_fitted(self, state: Mapping[str, Any]) -> FittedStep:
        """Rebuild the fitted step from its state. See the base class."""
        from prognos._backends.steps import load_removal

        return load_removal(state)


@dataclass(frozen=True, slots=True, kw_only=True)
class RemoveRedundantCovariates(PreprocessingStep):
    """Drop covariates that carry no information given the others.

    These are covariates with the same value for everyone, and one level of each set of
    mutually exclusive covariates (such as one age group). It is not part of any
    built-in model's default preprocessing; add it for parity with R
    PatientLevelPrediction.
    """

    def fit(self, training: TrainingData) -> FittedStep:
        """Learn which covariates are redundant in the training rows. See the base class."""
        from prognos._backends.steps import fit_remove_redundant

        return fit_remove_redundant(training.features)

    def load_fitted(self, state: Mapping[str, Any]) -> FittedStep:
        """Rebuild the fitted step from its state. See the base class."""
        from prognos._backends.steps import load_removal

        return load_removal(state)


@dataclass(frozen=True, slots=True)
class Normalize(PreprocessingStep):
    """Scale numeric covariates.

    Args:
        method: ``"max"`` divides each covariate by its largest absolute value in the
            training data; absent entries stay absent so the data stays sparse.
            ``"robust"`` centres each non-binary covariate on its training median,
            divides by its training interquartile range (falling back to 1 when the
            IQR is 0), and squashes with ``z / sqrt(1 + (z / 3) ** 2)``, which keeps
            every value between -3 and 3. For covariates whose absence means zero
            (such as counts and scores), implicit zeros are included in the median
            and IQR and transformed when ``median != 0`` so ordering is preserved
            (sparse covariates with ``median == 0`` stay sparse). For covariates
            whose absence is unknown (such as measurements), quantiles are taken over
            stored values only and absent entries are left alone; pair with `Impute`
            to fill missing measurements.
    """

    method: Literal["max", "robust"] = "max"

    def __post_init__(self) -> None:
        if self.method not in ("max", "robust"):
            raise SpecError(
                message(
                    "Normalize method must be 'max' or 'robust'.",
                    "These are the two scalings supported for sparse covariates.",
                    "Pass one of them.",
                    self.method,
                )
            )

    def fit(self, training: TrainingData) -> FittedStep:
        """Learn the scale of each covariate from the training rows. See the base class."""
        from prognos._backends.steps import fit_normalize_max, fit_normalize_robust

        if self.method == "robust":
            return fit_normalize_robust(training.features)
        return fit_normalize_max(training.features)

    def load_fitted(self, state: Mapping[str, Any]) -> FittedStep:
        """Rebuild the fitted step from its state. See the base class."""
        from prognos._backends.steps import load_robust_scaling, load_scaling

        if self.method == "robust":
            return load_robust_scaling(state)
        return load_scaling(state)


@dataclass(frozen=True, slots=True)
class Impute(PreprocessingStep):
    """Fill in numeric covariates that are missing and do not mean zero when absent.

    Args:
        method: The value to use, computed on the training data.
        add_indicator: Add a binary covariate that marks where a value was filled in.
    """

    method: Literal["median", "mean"] = "median"
    add_indicator: bool = field(default=True, kw_only=True)

    def __post_init__(self) -> None:
        if self.method not in ("median", "mean"):
            raise SpecError(
                message(
                    "Impute method must be 'median' or 'mean'.",
                    "The filled-in value is the median or the mean of the training values.",
                    "Pass one of them.",
                    self.method,
                )
            )
        if not isinstance(self.add_indicator, bool):
            raise SpecError(
                message(
                    "add_indicator must be True or False.",
                    "It says whether to add a covariate that marks filled-in values.",
                    "Pass a bool.",
                    self.add_indicator,
                )
            )

    def fit(self, training: TrainingData) -> FittedStep:
        """Learn the values to fill in from the training rows. See the base class."""
        from prognos._backends.steps import fit_impute

        return fit_impute(training.features, self.method, self.add_indicator)

    def load_fitted(self, state: Mapping[str, Any]) -> FittedStep:
        """Rebuild the fitted step from its state. See the base class."""
        from prognos._backends.steps import load_imputation

        return load_imputation(state)


@dataclass(frozen=True, slots=True)
class LogTransform(PreprocessingStep):
    """Apply ``sign(x) * log1p(|x|)`` to non-binary covariates while preserving sparsity.

    Maps ``0`` to ``0`` so absent entries stay absent and CSR sparsity is preserved.
    Unstored entries on ``missing_means_zero=False`` columns (such as numeric
    measurements) stay unstored. Recommended before ``Normalize(method="max")`` for
    linear and Cox models fitted on heavy-tailed MEDS-Tab per-concept counts.

    Args:
        columns: Which non-binary covariates to transform:

            - ``"counts"`` (default): non-binary covariates whose absence means zero
              (per-concept counts, domain counts, comorbidity scores, continuous age).
            - ``"non_binary"``: every non-binary covariate, including numeric
              measurement and observation summaries.
    """

    columns: Literal["counts", "non_binary"] = "counts"

    def __post_init__(self) -> None:
        if self.columns not in ("counts", "non_binary"):
            raise SpecError(
                message(
                    "LogTransform columns must be 'counts' or 'non_binary'.",
                    "It selects which non-binary covariates are log1p-transformed.",
                    "Pass 'counts' or 'non_binary'.",
                    self.columns,
                )
            )

    def fit(self, training: TrainingData) -> FittedStep:
        """Select the training covariates to log1p-transform. See the base class."""
        from prognos._backends.steps import fit_log_transform

        return fit_log_transform(training.features, self.columns)

    def load_fitted(self, state: Mapping[str, Any]) -> FittedStep:
        """Rebuild the fitted step from its state. See the base class."""
        from prognos._backends.steps import load_log_transform

        return load_log_transform(state)
