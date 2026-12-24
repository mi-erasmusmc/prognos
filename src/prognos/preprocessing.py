"""Preprocessing steps that are fitted on training data and travel with the model.

A step is a specification. It is fitted inside each cross-validation fold and again on
the whole training set; the fitted parameters are stored in the model and replayed at
prediction. Steps run in the order given.
"""

from __future__ import annotations

import dataclasses
import math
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
    "PresenceIndicators",
    "QuantileSplines",
    "RemoveRareCovariates",
    "RemoveRedundantCovariates",
    "ScreenedInteractions",
    "linear",
    "linear_max",
    "plp",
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

    Always drops covariates that take the same value in every training row. By default
    (``one_hot=True, duplicates=False``), also drops one reference level of each set of
    mutually exclusive binary covariates (such as one age group) for parity with R
    PatientLevelPrediction.

    Set ``duplicates=True`` (typically with ``one_hot=False`` to keep symmetric one-hot
    levels under L1 regularisation) to drop exact bit-for-bit duplicate columns such as
    single-descendant ancestor rollups and identical lookback windows, preferring the
    most specific concept and narrowest window.

    Args:
        one_hot: Drop one reference level from each mutually exclusive binary analysis
            group. Default ``True``.
        duplicates: Drop exact bit-for-bit duplicate columns on training rows (zero-copy
            parallel Rust screening). Default ``False``.
    """

    one_hot: bool = field(default=True, metadata={"omit_if_default": True})
    duplicates: bool = field(default=False, metadata={"omit_if_default": True})

    def __post_init__(self) -> None:
        for field_name in ("one_hot", "duplicates"):
            val = getattr(self, field_name)
            if not isinstance(val, bool):
                raise SpecError(
                    message(
                        f"RemoveRedundantCovariates {field_name} must be True or False.",
                        "It selects which kinds of redundant covariates to drop.",
                        "Pass a bool.",
                        val,
                    )
                )

    def fit(self, training: TrainingData) -> FittedStep:
        """Learn which covariates are redundant in the training rows. See the base class."""
        from prognos._backends.steps import fit_remove_redundant

        return fit_remove_redundant(
            training.features, one_hot=self.one_hot, duplicates=self.duplicates
        )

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
            stored values only and absent entries are left alone: because the odd
            squash maps the training median to ``0``, absent entries already equal the
            training median without dense `Impute` filling for linear and Cox models.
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
              (per-concept counts, domain counts, comorbidity scores, continuous age),
              excluding bounded ``Concepts(value="recency")`` covariates.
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


@dataclass(frozen=True, slots=True)
class PresenceIndicators(PreprocessingStep):
    """Add sparse binary indicators for non-zero counts and recorded measurements.

    Unlike `Impute` (whose missingness indicators are dense ``1`` for absent labs), these
    indicators are ``1`` where a covariate is present/recorded and ``0`` (unstored) where
    absent, preserving CSR sparsity. Pairing `PresenceIndicators` with `LogTransform`,
    `Normalize(method="robust")`, and `QuantileSplines` lets linear models separate
    "was the event or test present at all?" from its continuous magnitude without dense
    imputation.

    Args:
        columns: Which covariates receive binary presence indicators:

            - ``"all"`` (default): both multi-valued count covariates
              (``missing_means_zero=True``, excluding demographics, taking at least two
              distinct non-zero training values) and unknown-absence covariates
              (``missing_means_zero=False``, such as lab measurements).
            - ``"counts"``: only multi-valued count covariates (emits ``1`` when non-zero).
            - ``"measurements"``: only unknown-absence covariates (emits ``1`` whenever a
              value is stored, including an explicit recorded ``0``).
    """

    columns: Literal["all", "counts", "measurements"] = "all"

    def __post_init__(self) -> None:
        if self.columns not in ("all", "counts", "measurements"):
            raise SpecError(
                message(
                    "PresenceIndicators columns must be 'all', 'counts', or 'measurements'.",
                    "It selects which covariates receive sparse binary presence indicators.",
                    "Pass 'all', 'counts', or 'measurements'.",
                    self.columns,
                )
            )

    def fit(self, training: TrainingData) -> FittedStep:
        """Select the training covariates that receive presence indicators. See the base class."""
        from prognos._backends.steps import fit_presence_indicators

        return fit_presence_indicators(training.features, self.columns)

    def load_fitted(self, state: Mapping[str, Any]) -> FittedStep:
        """Rebuild the fitted step from its state. See the base class."""
        from prognos._backends.steps import load_presence_indicators

        return load_presence_indicators(state)


@dataclass(frozen=True, slots=True)
class QuantileSplines(PreprocessingStep):
    """Expand continuous covariates into centred sparse piecewise-linear (PLE) bins.

    For each selected covariate with at least ``min_observations`` finite training values,
    learns up to ``bins + 1`` deduplicated quantile knots ``e_0 < ... < e_B`` across
    ``quantile_range`` and a centre ``c`` (the training median for measurements and dense
    demographics, or ``0`` for sparse count covariates). Each observed value ``x`` maps to
    ``B`` bounded basis functions:

    ``z_b(x) = clip((x - e_b) / (e_{b+1} - e_b), 0, 1) - ple_b(c)``

    Centring at ``c`` keeps absent values equal to the centre (``0`` across all bins),
    bounds every entry to ``[-1, 1]``, emits at most half the bins for any observation,
    and makes L1 regularisation penalise total variation of the learned univariate curve.

    Args:
        bins: Maximum number of piecewise-linear bins per expanded covariate (>= 2).
            Default ``8``.
        columns: Which non-binary covariates to expand:

            - ``"continuous"`` (default): unknown-absence covariates (measurements and
              numeric observations) plus continuous non-binary ``Demographics`` covariates
              (such as age).
            - ``"non_binary"``: every non-binary covariate, including count covariates.
        keep_linear: Keep the original linear column alongside its spline bins so L1
            regularisation can shrink toward a linear trend when non-linearity is not
            needed. Set ``False`` to replace expanded columns with their spline bins.
        min_observations: Minimum number of finite training observations required to
            expand a covariate (>= 2). Default ``50``.
        quantile_range: Lower and upper quantile bounds ``(low, high)`` with
            ``0 <= low < high <= 1`` for the outer knots. Values beyond the outer knots
            saturate at the boundary. Default ``(0.01, 0.99)``.
    """

    bins: int = 8
    columns: Literal["continuous", "non_binary"] = "continuous"
    keep_linear: bool = True
    min_observations: int = 50
    quantile_range: tuple[float, float] = (0.01, 0.99)

    def __post_init__(self) -> None:
        if isinstance(self.bins, bool) or not isinstance(self.bins, int) or self.bins < 2:
            raise SpecError(
                message(
                    "QuantileSplines bins must be a whole number >= 2.",
                    "A piecewise-linear spline needs at least two intervals to model curvature.",
                    "Pass an integer >= 2 (such as 8).",
                    self.bins,
                )
            )
        if self.columns not in ("continuous", "non_binary"):
            raise SpecError(
                message(
                    "QuantileSplines columns must be 'continuous' or 'non_binary'.",
                    "It selects which non-binary covariates are expanded into spline bins.",
                    "Pass 'continuous' or 'non_binary'.",
                    self.columns,
                )
            )
        if not isinstance(self.keep_linear, bool):
            raise SpecError(
                message(
                    "QuantileSplines keep_linear must be True or False.",
                    "It says whether to retain the original linear column alongside its bins.",
                    "Pass a bool.",
                    self.keep_linear,
                )
            )
        if (
            isinstance(self.min_observations, bool)
            or not isinstance(self.min_observations, int)
            or self.min_observations < 2
        ):
            raise SpecError(
                message(
                    "QuantileSplines min_observations must be a whole number >= 2.",
                    "At least two training observations are needed to estimate quantile knots.",
                    "Pass an integer >= 2 (such as 50).",
                    self.min_observations,
                )
            )
        qr = self.quantile_range
        if not isinstance(qr, tuple | list) or len(qr) != 2:
            raise SpecError(
                message(
                    "QuantileSplines quantile_range must be a pair (low, high).",
                    "The two bounds set the outermost quantile knots in [0, 1].",
                    "Pass a tuple of two floats such as (0.01, 0.99).",
                    qr,
                )
            )
        lo, hi = qr
        if (
            isinstance(lo, bool)
            or isinstance(hi, bool)
            or not isinstance(lo, int | float)
            or not isinstance(hi, int | float)
            or not math.isfinite(lo)
            or not math.isfinite(hi)
            or not (0.0 <= float(lo) < float(hi) <= 1.0)
        ):
            raise SpecError(
                message(
                    "QuantileSplines quantile_range bounds must satisfy 0 <= low < high <= 1.",
                    "Quantile knots must be finite probabilities in strictly ascending order.",
                    "Pass a tuple such as (0.01, 0.99).",
                    qr,
                )
            )
        object.__setattr__(self, "quantile_range", (float(lo), float(hi)))

    def fit(self, training: TrainingData) -> FittedStep:
        """Learn quantile knots and centres from training rows only. See the base class."""
        from prognos._backends.steps import fit_quantile_splines

        return fit_quantile_splines(
            training.features,
            bins=self.bins,
            columns=self.columns,
            keep_linear=self.keep_linear,
            min_observations=self.min_observations,
            quantile_range=self.quantile_range,
        )

    def load_fitted(self, state: Mapping[str, Any]) -> FittedStep:
        """Rebuild the fitted step from its state. See the base class."""
        from prognos._backends.steps import load_quantile_splines

        return load_quantile_splines(state)


@dataclass(frozen=True, slots=True, kw_only=True)
class ScreenedInteractions(PreprocessingStep):
    """Screen and add sparse pairwise interaction terms inside each training fold.

    Fits a fast Stage-1 L1 regression on the preprocessed training rows to shortlist
    strong main effects (logistic regression for binary outcomes; Cox proportional
    hazards regression for survival outcomes), then adds two sparse interaction pools:

    1. **Demographic interactions:** continuous age and a single sex indicator crossed
       with the top ``demographic_predictors`` non-demographic main effects.
    2. **Residual-screened clinical pairs:** unordered pairs among the top
       ``candidate_predictors`` main effects whose model-based Rao score ``|z|``
       against the Stage-1 residuals is at least ``min_z`` (capped at ``max_pairs``).
       Binary models use Pearson residuals ``y - p_hat`` with variance weights
       ``p_hat * (1 - p_hat)``; survival models use Breslow Martingale residuals
       ``delta - H_0(T) * exp(eta)`` with predictable variance weights
       ``H_0(T) * exp(eta)``.

    Every pair requires at least ``min_joint_count`` training patients where both
    covariates are non-zero. Needs the ``prognos[cyclops]`` extra.

    Args:
        demographic_predictors: Number of strongest non-demographic main-effect
            predictors crossed with continuous age and sex (``0`` disables
            demographic interactions). Default ``40``.
        candidate_predictors: Number of strongest main-effect predictors screened
            pairwise against Stage-1 residuals (``0`` disables residual screening).
            Default ``60``.
        max_pairs: Maximum number of residual-screened clinical pairs to keep
            (``0`` disables residual screening). Default ``60``.
        min_z: Minimum absolute Rao score ``|z|`` required to keep a
            residual-screened pair. Default ``2.8``.
        min_joint_count: Minimum number of training rows where both covariates are
            non-zero (>= 1). Default ``30``.
        scale: Positive multiplier applied to each interaction product column
            (values below ``1`` apply stronger L1 shrinkage to interactions than to
            main effects). Default ``1.0``.
        stage1_variance: Laplace prior variance for the Stage-1 main-effects L1 fit.
            Default ``0.05``.
        stage1_tolerance: Convergence tolerance on the duality gap for Stage-1.
            Default ``1e-3``.
        stage1_max_iterations: Iteration limit for the Stage-1 fit (>= 1).
            Default ``300``.
        outcome_type: Stage-1 outcome model: ``"auto"`` (default, follows the
            estimator's ``outcome_type`` on ``TrainingData``), ``"binary"``
            (logistic L1 + Pearson residuals), or ``"survival"`` (Cox L1 + Breslow
            Martingale residuals).
    """

    demographic_predictors: int = 40
    candidate_predictors: int = 60
    max_pairs: int = 60
    min_z: float = 2.8
    min_joint_count: int = 30
    scale: float = 1.0
    stage1_variance: float = 0.05
    stage1_tolerance: float = 1e-3
    stage1_max_iterations: int = 300
    outcome_type: Literal["auto", "binary", "survival"] = field(
        default="auto", metadata={"omit_if_default": True}
    )

    def __post_init__(self) -> None:
        if self.outcome_type not in ("auto", "binary", "survival"):
            raise SpecError(
                message(
                    "ScreenedInteractions outcome_type must be 'auto', 'binary', or 'survival'.",
                    "It selects whether Stage-1 screening fits a logistic or Cox model.",
                    "Pass 'auto', 'binary', or 'survival'.",
                    self.outcome_type,
                )
            )
        for field_name, min_val in (
            ("demographic_predictors", 0),
            ("candidate_predictors", 0),
            ("max_pairs", 0),
            ("min_joint_count", 1),
            ("stage1_max_iterations", 1),
        ):
            val = getattr(self, field_name)
            if isinstance(val, bool) or not isinstance(val, int) or val < min_val:
                raise SpecError(
                    message(
                        f"ScreenedInteractions {field_name} must be a whole number >= {min_val}.",
                        "It controls the interaction screening budget or minimum support.",
                        f"Pass an integer >= {min_val}.",
                        val,
                    )
                )
        for field_name, strict_pos in (
            ("min_z", False),
            ("scale", True),
            ("stage1_variance", True),
            ("stage1_tolerance", True),
        ):
            val = getattr(self, field_name)
            ok = (
                not isinstance(val, bool)
                and isinstance(val, int | float)
                and math.isfinite(val)
                and (float(val) > 0.0 if strict_pos else float(val) >= 0.0)
            )
            if not ok:
                bound = "> 0" if strict_pos else ">= 0"
                raise SpecError(
                    message(
                        f"ScreenedInteractions {field_name} must be a finite number {bound}.",
                        "It controls the interaction screening threshold, scale, or Stage-1 fit.",
                        f"Pass a finite float {bound}.",
                        val,
                    )
                )
            object.__setattr__(self, field_name, float(val))

    def fit(self, training: TrainingData) -> FittedStep:
        """Screen candidate pairwise interactions on training rows only. See the base class."""
        from prognos._backends.steps import fit_screened_interactions

        return fit_screened_interactions(
            training,
            demographic_predictors=self.demographic_predictors,
            candidate_predictors=self.candidate_predictors,
            max_pairs=self.max_pairs,
            min_z=self.min_z,
            min_joint_count=self.min_joint_count,
            scale=self.scale,
            stage1_variance=self.stage1_variance,
            stage1_tolerance=self.stage1_tolerance,
            stage1_max_iterations=self.stage1_max_iterations,
            outcome_type=self.outcome_type,
        )

    def load_fitted(self, state: Mapping[str, Any]) -> FittedStep:
        """Rebuild the fitted step from its state. See the base class."""
        from prognos._backends.steps import load_screened_interactions

        return load_screened_interactions(state)


def linear(
    *,
    min_fraction: float = 0.001,
    min_count: int | None = None,
    spline_bins: int = 8,
    interactions: bool | ScreenedInteractions = False,
) -> tuple[PreprocessingStep, ...]:
    """Return the default sparse non-linear preprocessing pipeline for linear and Cox models.

    Steps:

    1. ``RemoveRareCovariates(min_fraction, min_count)``
    2. ``PresenceIndicators(columns="all")``
    3. ``RemoveRedundantCovariates(one_hot=False, duplicates=True)`` (drops constant
       columns, exact-duplicate collinear ancestors, and redundant presence/recorded
       indicators while keeping symmetric one-hot levels for L1 regularisation)
    4. ``LogTransform(columns="counts")``
    5. ``Normalize(method="robust")`` (centres missing measurements at ``0`` without
       dense imputation)
    6. ``QuantileSplines(bins=spline_bins, columns="continuous")``
    7. Optionally ``ScreenedInteractions()`` when ``interactions`` is ``True`` or a
       `ScreenedInteractions` specification.

    Args:
        min_fraction: Minimum training share for `RemoveRareCovariates`. Default ``0.001``.
        min_count: Optional minimum training count for `RemoveRareCovariates`.
        spline_bins: Maximum bins for `QuantileSplines`. Default ``8``.
        interactions: ``False`` (default) for the fast linear pipeline, ``True`` to append
            a default `ScreenedInteractions`, or a customised `ScreenedInteractions`
            instance.

    Returns:
        An ordered tuple of preprocessing steps.

    Raises:
        SpecError: If ``interactions`` is neither a bool nor a `ScreenedInteractions`.
    """
    steps: list[PreprocessingStep] = [
        RemoveRareCovariates(min_fraction=min_fraction, min_count=min_count),
        PresenceIndicators(columns="all"),
        RemoveRedundantCovariates(one_hot=False, duplicates=True),
        LogTransform(columns="counts"),
        Normalize(method="robust"),
        QuantileSplines(bins=spline_bins, columns="continuous"),
    ]
    if isinstance(interactions, bool):
        if interactions:
            steps.append(ScreenedInteractions())
    elif isinstance(interactions, ScreenedInteractions):
        steps.append(interactions)
    else:
        raise SpecError(
            message(
                "linear() interactions must be a bool or ScreenedInteractions.",
                "Pass True for default screened interactions, False to omit them, or a "
                "ScreenedInteractions instance.",
                "Pass False, True, or ScreenedInteractions(...).",
                interactions,
            )
        )
    return tuple(steps)


def linear_max(
    *,
    min_fraction: float = 0.001,
    min_count: int | None = None,
    spline_bins: int = 8,
    demographic_predictors: int = 40,
    candidate_predictors: int = 60,
    max_pairs: int = 60,
    min_z: float = 2.8,
    min_joint_count: int = 30,
    scale: float = 1.0,
    outcome_type: Literal["auto", "binary", "survival"] = "auto",
) -> tuple[PreprocessingStep, ...]:
    """Return `linear` with `ScreenedInteractions` enabled for maximum linear accuracy.

    Args:
        min_fraction: Minimum training share for `RemoveRareCovariates`. Default ``0.001``.
        min_count: Optional minimum training count for `RemoveRareCovariates`.
        spline_bins: Maximum bins for `QuantileSplines`. Default ``8``.
        demographic_predictors: Passed to `ScreenedInteractions`. Default ``40``.
        candidate_predictors: Passed to `ScreenedInteractions`. Default ``60``.
        max_pairs: Passed to `ScreenedInteractions`. Default ``60``.
        min_z: Passed to `ScreenedInteractions`. Default ``2.8``.
        min_joint_count: Passed to `ScreenedInteractions`. Default ``30``.
        scale: Passed to `ScreenedInteractions`. Default ``1.0``.
        outcome_type: Passed to `ScreenedInteractions`. Default ``"auto"``.

    Returns:
        The seven-step linear preprocessing pipeline ending with `ScreenedInteractions`.
    """
    return linear(
        min_fraction=min_fraction,
        min_count=min_count,
        spline_bins=spline_bins,
        interactions=ScreenedInteractions(
            demographic_predictors=demographic_predictors,
            candidate_predictors=candidate_predictors,
            max_pairs=max_pairs,
            min_z=min_z,
            min_joint_count=min_joint_count,
            scale=scale,
            outcome_type=outcome_type,
        ),
    )


def plp(
    *,
    min_fraction: float = 0.001,
    min_count: int | None = None,
    remove_redundant: bool = False,
) -> tuple[PreprocessingStep, ...]:
    """Return classic OHDSI PatientLevelPrediction preprocessing.

    Keeps the direct Parquet-to-Cyclops streaming path and full R
    ``PatientLevelPrediction::savePlpModel`` export compatibility when paired with
    `Covariates.plp`.

    Args:
        min_fraction: Minimum training share for `RemoveRareCovariates`. Default ``0.001``.
        min_count: Optional minimum training count for `RemoveRareCovariates`.
        remove_redundant: Include `RemoveRedundantCovariates` between rare-feature
            removal and max normalisation. Default ``False``.

    Returns:
        An ordered tuple of preprocessing steps.

    Raises:
        SpecError: If ``remove_redundant`` is not a bool.
    """
    if not isinstance(remove_redundant, bool):
        raise SpecError(
            message(
                "plp() remove_redundant must be True or False.",
                "It says whether to include RemoveRedundantCovariates.",
                "Pass a bool.",
                remove_redundant,
            )
        )
    steps: list[PreprocessingStep] = [
        RemoveRareCovariates(min_fraction=min_fraction, min_count=min_count)
    ]
    if remove_redundant:
        steps.append(RemoveRedundantCovariates())
    steps.append(Normalize(method="max"))
    return tuple(steps)
