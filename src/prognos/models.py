"""The models that ship with prognos.

Each class is a specification: constructing one does nothing but record its
hyperparameters. A hyperparameter may be a single value or a search such as
``Choice((4, 6, 8))``; searches are resolved by cross-validation when the model is fitted.

Each model has a default preprocessing, stated on its class. Passing ``preprocessing``
to ``fit`` or ``develop`` replaces it.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from dataclasses import replace as _replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, ClassVar, Literal, NamedTuple, Protocol

from prognos._errors import DataError, SpecError, message
from prognos._errors import check_choice as _check_choice
from prognos._errors import fail_field as _fail
from prognos._errors import is_int as _is_int
from prognos._errors import is_number as _is_number
from prognos._tuning import Choice, LogUniform, Search, Uniform
from prognos.extend import Estimator, FittedEstimator, OutcomeType, TrainingData, register
from prognos.preprocessing import (
    Impute,
    Normalize,
    PreprocessingStep,
    RemoveRareCovariates,
    RemoveRedundantCovariates,
)
from prognos.preprocessing import linear as _linear_preprocessing

if TYPE_CHECKING:
    from typing import Self

__all__ = [
    "MLP",
    "CoxRegression",
    "LightGBM",
    "LogisticRegression",
    "Penalty",
    "ResNet",
    "SklearnClassifier",
    "SklearnLike",
    "SurvivalLightGBM",
    "SurvivalXGBoost",
    "Transformer",
    "XGBoost",
]

Penalty = Literal["lasso", "ridge"]


class _Rule(NamedTuple):
    """The allowed values of one numeric hyperparameter."""

    whole: bool
    low: float
    high: float = math.inf
    low_open: bool = False
    high_open: bool = False
    searchable: bool = True


_COUNT = _Rule(whole=True, low=1)
_MAX_BIN = _Rule(whole=True, low=2, searchable=False)
_POSITIVE = _Rule(whole=False, low=0, low_open=True)
_NON_NEGATIVE = _Rule(whole=False, low=0)
_SHARE = _Rule(whole=False, low=0, high=1, low_open=True)
_DROPOUT = _Rule(whole=False, low=0, high=1, high_open=True)


def _check_xgboost_device(owner: str, value: object) -> str:
    """Validate XGBoost ``device`` (``'cpu'``, ``'auto'``, ``'cuda'``, or ``'cuda:<idx>'``)."""
    if not isinstance(value, str) or not value:
        _fail(
            owner,
            "device",
            "must be 'cpu', 'auto', 'cuda', or 'cuda:<index>'",
            "It selects whether XGBoost trains on CPU or CUDA GPU.",
            "Pass 'cpu', 'auto', 'cuda', or 'cuda:0'.",
            value,
        )
    assert isinstance(value, str)
    if value in ("cpu", "auto", "cuda"):
        return value
    if value.startswith("cuda:"):
        idx_part = value[5:]
        if idx_part.isascii() and idx_part.isdigit():
            return f"cuda:{int(idx_part)}"
    _fail(
        owner,
        "device",
        "must be 'cpu', 'auto', 'cuda', or 'cuda:<index>'",
        "It selects whether XGBoost trains on CPU or CUDA GPU.",
        "Pass 'cpu', 'auto', 'cuda', or 'cuda:0'.",
        value,
    )
    raise AssertionError("unreachable")


def _bounds(rule: _Rule) -> str:
    low = f"{'above' if rule.low_open else 'at least'} {rule.low:g}"
    if math.isinf(rule.high):
        return low
    return f"{low} and {'below' if rule.high_open else 'at most'} {rule.high:g}"


def _inside(rule: _Rule, value: float) -> bool:
    above = value > rule.low if rule.low_open else value >= rule.low
    below = value < rule.high if rule.high_open else value <= rule.high
    return above and below


def _check_single(owner: str, name: str, value: object, rule: _Rule) -> float:
    kind = "a whole number" if rule.whole else "a number"
    if not (_is_int(value) if rule.whole else _is_number(value)):
        _fail(
            owner,
            name,
            f"must be {kind} {_bounds(rule)}",
            "Other values are not defined for this hyperparameter.",
            f"Pass {kind}.",
            value,
        )
    assert isinstance(value, (int, float))
    if not _inside(rule, value):
        _fail(
            owner,
            name,
            f"must be {_bounds(rule)}",
            "Values outside this range are not defined for this hyperparameter.",
            "Pass a value inside the range.",
            value,
        )
    return value if rule.whole else float(value)


def _check_hyperparameter(owner: str, name: str, value: object, rule: _Rule) -> object:
    """Check one hyperparameter, a single value or a search, and return it normalised.

    Whole numbers stay ``int``; other numbers become ``float``, also inside a search, so
    that equal specifications have equal JSON and equal hashes.
    """
    if not isinstance(value, Search):
        return _check_single(owner, name, value, rule)
    if not rule.searchable:
        _fail(
            owner,
            name,
            "cannot be searched",
            "It is a training option, not a hyperparameter that is tuned.",
            "Pass a single value.",
            value,
        )
    if isinstance(value, Choice):
        return Choice(tuple(_check_single(owner, name, item, rule) for item in value.values))
    if isinstance(value, (Uniform, LogUniform)) and not rule.whole:
        for bound in (value.low, value.high):
            if not _inside(rule, bound):
                _fail(
                    owner,
                    name,
                    f"must be searched within {_bounds(rule)}",
                    "Part of the range is not defined for this hyperparameter.",
                    "Narrow the range.",
                    value,
                )
        return value
    _fail(
        owner,
        name,
        "takes whole numbers, so it can only be searched with Choice"
        if rule.whole
        else "uses an unknown kind of search",
        "Only Choice, Uniform and LogUniform are defined.",
        "Use Choice([...]) with the candidate values.",
        value,
    )


def _check_rules(estimator: object, rules: Mapping[str, _Rule]) -> None:
    owner = type(estimator).__name__
    for name, rule in rules.items():
        value = _check_hyperparameter(owner, name, getattr(estimator, name), rule)
        object.__setattr__(estimator, name, value)


def _check_penalty(owner: str, value: object) -> object:
    if not isinstance(value, Search):
        _check_choice(owner, "penalty", value, ("lasso", "ridge"))
        return value
    if isinstance(value, Choice):
        for item in value.values:
            _check_choice(owner, "penalty", item, ("lasso", "ridge"))
        return Choice(tuple(value.values))
    _fail(
        owner,
        "penalty",
        "takes 'lasso' or 'ridge', so it can only be searched with Choice",
        "Only Choice is defined for categorical hyperparameters.",
        "Use Choice(['lasso', 'ridge']).",
        value,
    )


def _check_regression(estimator: LogisticRegression | CoxRegression) -> None:
    object.__setattr__(
        estimator,
        "penalty",
        _check_penalty(type(estimator).__name__, estimator.penalty),
    )
    _check_rules(
        estimator,
        {
            "variance": _POSITIVE,
            "tolerance": _POSITIVE._replace(searchable=False),
            "max_iterations": _COUNT._replace(searchable=False),
        },
    )


_NEURAL_PREPROCESSING: tuple[PreprocessingStep, ...] = (
    RemoveRareCovariates(),
    Normalize(),
    Impute(),
)

_TREE_PREPROCESSING: tuple[PreprocessingStep, ...] = (
    RemoveRareCovariates(),
    RemoveRedundantCovariates(one_hot=False, duplicates=True),
)


def _check_min_child_weight(owner: str, value: object) -> object:
    if value == "auto":
        return "auto"
    return _check_hyperparameter(owner, "min_child_weight", value, _NON_NEGATIVE)


def _check_binary_tree_calibration(owner: str, calibrate: object, bagging_folds: int) -> None:
    _check_choice(owner, "calibrate", calibrate, ("platt", "none"))
    if calibrate == "platt" and bagging_folds < 2:
        raise SpecError(
            message(
                f"{owner} calibrate='platt' requires bagging_folds >= 2.",
                "Out-of-fold Platt recalibration needs at least 2 internal bagging folds "
                "to compute distribution-matched out-of-fold margins.",
                "Set bagging_folds >= 2 (default 5) or pass calibrate='none' for a single "
                "unbagged fit.",
                {"calibrate": calibrate, "bagging_folds": bagging_folds},
            )
        )


class SklearnLike(Protocol):
    """What `SklearnClassifier` needs from a classifier: the scikit-learn API."""

    def fit(self, X: Any, y: Any) -> Self:
        """Fit the classifier."""
        ...

    def predict_proba(self, X: Any) -> Any:
        """Return class probabilities, one column per class."""
        ...

    def set_params(self, **params: Any) -> Self:
        """Set estimator hyperparameters (used during hyperparameter search)."""
        ...

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Return the hyperparameters."""
        ...


@dataclass(frozen=True, slots=True, kw_only=True)
class LogisticRegression(Estimator):
    """Regularised logistic regression, fitted by Cyclops.

    Needs the ``prognos[cyclops]`` extra. Default preprocessing:
    ``prognos.preprocessing.linear(interactions=self.interactions)`` (rare-feature
    removal, sparse presence indicators, exact-duplicate column deduplication, log1p
    count transform, robust normalisation, and continuous quantile splines, plus
    ``ScreenedInteractions()`` when ``interactions=True``). Use
    ``prognos.preprocessing.plp()`` for classic R PatientLevelPrediction preprocessing.

    Args:
        penalty: ``"lasso"`` (a Laplace prior, which sets most coefficients to zero) or
            ``"ridge"`` (a normal prior).
        variance: The prior variance; larger means less shrinkage. The default searches
            between 0.001 and 10 on a logarithmic scale by cross-validation.
        tolerance: Convergence tolerance on the duality gap.
        max_iterations: Upper limit on iterations.
        interactions: When ``True``, append `ScreenedInteractions` to the default
            preprocessing pipeline to model pairwise demographic and clinical
            interactions. Default ``False``.
    """

    parallel_folds: ClassVar[bool] = True
    _adaptive_variance_search: ClassVar[bool] = True

    penalty: Penalty | Search[Penalty] = "lasso"
    variance: float | Search[float] = LogUniform(0.001, 10.0)
    tolerance: float = 1e-6
    max_iterations: int = 5000
    interactions: bool = field(default=False, metadata={"omit_if_default": True})

    def fit(self, training: TrainingData) -> FittedEstimator:
        """Fit the regression on the given rows with Cyclops; see `Estimator.fit`."""
        from prognos._backends.cyclops import fit_logistic

        return fit_logistic(self, training)

    def load_fitted(self, directory: str | os.PathLike[str]) -> FittedEstimator:
        """Read coefficients written by ``save``; see `Estimator.load_fitted`."""
        from prognos._backends.cyclops import load_logistic

        return load_logistic(directory)

    def __post_init__(self) -> None:
        _check_regression(self)
        if not isinstance(self.interactions, bool):
            raise SpecError(
                message(
                    "LogisticRegression interactions must be True or False.",
                    "It controls whether ScreenedInteractions is added to default preprocessing.",
                    "Pass a bool.",
                    self.interactions,
                )
            )

    def default_preprocessing(self) -> Sequence[PreprocessingStep]:
        """Return ``prognos.preprocessing.linear(interactions=self.interactions)``."""
        return _linear_preprocessing(interactions=self.interactions)


@dataclass(frozen=True, slots=True, kw_only=True)
class CoxRegression(Estimator):
    """Regularised Cox proportional hazards regression, fitted by Cyclops.

    Treats the outcome as time-to-event. Predicts the risk by any horizon inside the
    time-at-risk, using a Breslow baseline hazard. Needs the ``prognos[cyclops]`` extra.
    Default preprocessing: ``prognos.preprocessing.linear(interactions=self.interactions)``
    (rare-feature removal, presence indicators, exact-duplicate column deduplication,
    log-transformed counts, robust normalisation, and continuous quantile splines, plus
    survival-native ``ScreenedInteractions()`` when ``interactions=True``). Use
    ``prognos.preprocessing.plp()`` for classic R PatientLevelPrediction preprocessing.

    Death ends follow-up and is treated as censoring, like any other end of follow-up.
    The predicted risk is therefore the risk in the absence of death, which is higher
    than the observed share of people with the outcome when death is common. Competing
    risks are not modelled.

    Args:
        penalty: ``"lasso"`` or ``"ridge"``.
        variance: The prior variance. The default searches between 0.001 and 10 on a
            logarithmic scale by cross-validation.
        tolerance: Convergence tolerance on the duality gap.
        max_iterations: Upper limit on iterations.
        interactions: When ``True``, append `ScreenedInteractions` to the default
            preprocessing pipeline to model pairwise demographic and clinical
            interactions using Stage-1 Cox L1 Martingale residuals. Default ``False``.
    """

    outcome_type: ClassVar[OutcomeType] = "survival"
    parallel_folds: ClassVar[bool] = True
    _adaptive_variance_search: ClassVar[bool] = True

    penalty: Penalty | Search[Penalty] = "lasso"
    variance: float | Search[float] = LogUniform(0.001, 10.0)
    tolerance: float = 1e-6
    max_iterations: int = 5000
    interactions: bool = field(default=False, metadata={"omit_if_default": True})

    def __post_init__(self) -> None:
        _check_regression(self)
        if not isinstance(self.interactions, bool):
            raise SpecError(
                message(
                    "CoxRegression interactions must be True or False.",
                    "It controls whether ScreenedInteractions is added to default preprocessing.",
                    "Pass a bool.",
                    self.interactions,
                )
            )

    def fit(self, training: TrainingData) -> FittedEstimator:
        """Fit with Cyclops and add a Breslow baseline hazard; see `Estimator.fit`."""
        from prognos._backends.cyclops import fit_cox

        return fit_cox(self, training)

    def load_fitted(self, directory: str | os.PathLike[str]) -> FittedEstimator:
        """Read the state written by ``save``; see `Estimator.load_fitted`."""
        from prognos._backends.survival import load_cox

        return load_cox(directory)

    def default_preprocessing(self) -> Sequence[PreprocessingStep]:
        """Return ``prognos.preprocessing.linear(interactions=self.interactions)``."""
        return _linear_preprocessing(interactions=self.interactions)


@dataclass(frozen=True, slots=True, kw_only=True)
class XGBoost(Estimator):
    """Gradient-boosted trees, fitted by XGBoost. Needs the ``prognos[xgboost]`` extra.

    Default preprocessing: ``RemoveRareCovariates()``, followed by
    ``RemoveRedundantCovariates(one_hot=False, duplicates=True)``. Missing values are
    handled natively by the trees.

    During cross-validation tuning (when a validation split is supplied), each fold fits
    a single early-stopped booster for speed. For the final model refit
    (``validation=None``), the default runs a ``bagging_folds``-fold person-grouped
    bagged ensemble (``bagging_folds=5``) with nested early stopping per fold and
    2-parameter out-of-fold Platt calibration (``calibrate="platt"``), plus
    prevalence-scaled ``min_child_weight="auto"``
    (``max(1.0, min(25.0, 0.1 * n) * p * (1 - p))``). Pass
    ``bagging_folds=1, calibrate="none"`` for a single uncalibrated booster refit.

    Args:
        n_trees: Upper limit on the number of trees; early stopping may use fewer.
        max_depth: Maximum depth of a tree.
        learning_rate: Shrinkage applied to each tree.
        min_child_weight: Minimum total Hessian weight in a leaf, or ``"auto"`` (default)
            to scale with training outcome prevalence as
            ``max(1.0, min(25.0, 0.1 * n) * p * (1 - p))``.
        reg_lambda: L2 leaf weight regularisation.
        subsample: Share of rows used for each tree.
        colsample_bytree: Share of features considered for each tree.
        colsample_bynode: Share of features considered at each split node (default ``0.2``
            to accelerate split evaluation on wide sparse OMOP matrices while preserving
            tree-level feature interactions).
        max_bin: Maximum histogram bins per continuous/count feature (default ``64`` so
            wide mixed-type histograms remain cache-resident; binary indicators always use
            1 bin).
        device: Training device: ``"cpu"`` (default), ``"auto"``, ``"cuda"``, or
            ``"cuda:<index>"``. GPU training automatically checks estimated ELLPACK VRAM
            before allocating and falls back to CPU if the matrix would exceed free VRAM.
        early_stopping_rounds: Stop when the validation score has not improved for this
            many trees.
        bagging_folds: Number of person-grouped stratified folds bagged into the final
            ensemble (default ``5``). Set ``1`` (with ``calibrate="none"``) for a single
            booster refit.
        calibrate: Post-hoc risk calibration: ``"platt"`` (default, 2-parameter logistic
            recalibration fitted on the bagged out-of-fold margins) or ``"none"``.
    """

    parallel_folds: ClassVar[bool] = True
    validation_fraction: ClassVar[float] = 0.1

    n_trees: int | Search[int] = 300
    max_depth: int | Search[int] = Choice((4, 6))
    learning_rate: float | Search[float] = 0.05
    min_child_weight: float | Search[float] | Literal["auto"] = "auto"
    reg_lambda: float | Search[float] = Choice((1.0, 5.0, 20.0))
    subsample: float | Search[float] = 1.0
    colsample_bytree: float | Search[float] = 1.0
    colsample_bynode: float | Search[float] = 0.2
    max_bin: int = 64
    device: str = field(default="cpu", metadata={"omit_if_default": True})
    early_stopping_rounds: int = 25
    bagging_folds: int = 5
    calibrate: Literal["platt", "none"] = "platt"

    def __post_init__(self) -> None:
        object.__setattr__(self, "device", _check_xgboost_device("XGBoost", self.device))
        object.__setattr__(
            self,
            "min_child_weight",
            _check_min_child_weight("XGBoost", self.min_child_weight),
        )
        _check_rules(
            self,
            {
                "n_trees": _COUNT,
                "max_depth": _COUNT,
                "learning_rate": _SHARE,
                "reg_lambda": _NON_NEGATIVE,
                "subsample": _SHARE,
                "colsample_bytree": _SHARE,
                "colsample_bynode": _SHARE,
                "max_bin": _MAX_BIN,
                "early_stopping_rounds": _COUNT._replace(searchable=False),
                "bagging_folds": _COUNT._replace(searchable=False),
            },
        )
        _check_binary_tree_calibration("XGBoost", self.calibrate, self.bagging_folds)

    def default_preprocessing(self) -> Sequence[PreprocessingStep]:
        """Return rare-feature removal and exact-duplicate deduplication."""
        return _TREE_PREPROCESSING

    def fit(self, training: TrainingData) -> FittedEstimator:
        """Fit binary gradient-boosted trees with XGBoost; see `Estimator.fit`."""
        from prognos._backends.boosting import fit_boosting

        return fit_boosting(self, training)

    def load_fitted(self, directory: str | os.PathLike[str]) -> FittedEstimator:
        """Read trees written by ``save``; see `Estimator.load_fitted`."""
        from prognos._backends.boosting import load_boosting

        return load_boosting(directory)

    def with_rounds(self, rounds: int) -> XGBoost:
        """Return a copy capped at ``rounds`` trees for unbagged early-stopping refit.

        When ``bagging_folds >= 2``, each internal bag runs its own nested early stopping
        up to ``n_trees``, so ``self`` is returned unchanged.
        """
        if self.bagging_folds >= 2:
            return self
        bound = int(self.n_trees) if isinstance(self.n_trees, int) else rounds
        return _replace(self, n_trees=max(1, min(int(rounds), bound)))


def _check_lightgbm_max_depth(value: object, *, owner: str = "LightGBM") -> object:
    def _one(item: object) -> int | None:
        if item is None:
            return None
        if not _is_int(item):
            _fail(
                owner,
                "max_depth",
                "must be None (unlimited) or a whole number at least 1",
                "Other values are not defined for LightGBM tree depth.",
                "Pass None or a positive integer.",
                item,
            )
        assert isinstance(item, int)
        if item < 1:
            _fail(
                owner,
                "max_depth",
                "must be None (unlimited) or a whole number at least 1",
                "Other values are not defined for LightGBM tree depth.",
                "Pass None or a positive integer.",
                item,
            )
        return int(item)

    if not isinstance(value, Search):
        return _one(value)
    if isinstance(value, Choice):
        return Choice(tuple(_one(v) for v in value.values))
    _fail(
        owner,
        "max_depth",
        "takes whole numbers or None, so it can only be searched with Choice",
        "Only Choice is defined for max_depth.",
        "Use Choice([...]) with None or positive integer values.",
        value,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class LightGBM(Estimator):
    """Gradient-boosted decision trees, fitted by LightGBM. Needs ``prognos[lightgbm]``.

    Default preprocessing: ``RemoveRareCovariates()``, followed by
    ``RemoveRedundantCovariates(one_hot=False, duplicates=True)``. Count and binary
    covariates keep implicit zeros (``zero_as_missing=False``) while measurement
    covariates use zero-``NaN`` ``LGBM_DatasetAddFeaturesFrom`` with
    ``zero_as_missing=True`` (shifting stored readings within ``1e-35`` to ``1e-30``).

    During cross-validation tuning (when a validation split is supplied), each fold fits
    a single early-stopped booster for speed. For the final model refit
    (``validation=None``), the default runs a ``bagging_folds``-fold person-grouped
    bagged ensemble (``bagging_folds=5``) with nested early stopping per fold and
    2-parameter out-of-fold Platt calibration (``calibrate="platt"``), plus
    prevalence-scaled ``min_child_weight="auto"``. Pass
    ``bagging_folds=1, calibrate="none"`` for a single uncalibrated booster refit.

    Args:
        n_trees: Upper limit on the number of trees; early stopping may use fewer.
        num_leaves: Maximum number of leaves in one tree.
        max_depth: Maximum depth of a tree (``None`` means unlimited).
        learning_rate: Shrinkage applied to each tree.
        min_child_samples: Minimum number of rows in one leaf.
        min_child_weight: Minimum total Hessian weight in a leaf
            (``min_sum_hessian_in_leaf``), or ``"auto"`` (default) to scale with
            training outcome prevalence as
            ``max(1.0, min(25.0, 0.1 * n) * p * (1 - p))``.
        reg_lambda: L2 leaf weight regularization (``lambda_l2``).
        subsample: Share of rows bagged for each tree iteration.
        colsample_bytree: Share of features considered for each tree.
        max_bin: Maximum histogram bins per continuous/count feature (default ``63`` so
            wide mixed-type LightGBM sparse bin tables stay compact).
        early_stopping_rounds: Stop when the validation score has not improved for this
            many trees.
        bagging_folds: Number of person-grouped stratified folds bagged into the final
            ensemble (default ``5``). Set ``1`` (with ``calibrate="none"``) for a single
            booster refit.
        calibrate: Post-hoc risk calibration: ``"platt"`` (default, 2-parameter logistic
            recalibration fitted on the bagged out-of-fold margins) or ``"none"``.
    """

    # LightGBM's C++ library / OpenMP pool is unsafe under concurrent in-process
    # threads (observed signal crashes and 3x RSS spikes on wide MIMIC matrices).
    parallel_folds: ClassVar[bool] = False
    validation_fraction: ClassVar[float] = 0.1

    n_trees: int | Search[int] = 300
    num_leaves: int | Search[int] = Choice((15, 31))
    max_depth: int | Search[int | None] | None = None
    learning_rate: float | Search[float] = 0.05
    min_child_samples: int | Search[int] = 20
    min_child_weight: float | Search[float] | Literal["auto"] = "auto"
    reg_lambda: float | Search[float] = Choice((1.0, 5.0, 20.0))
    subsample: float | Search[float] = 1.0
    colsample_bytree: float | Search[float] = 1.0
    max_bin: int = 63
    early_stopping_rounds: int = 25
    bagging_folds: int = 5
    calibrate: Literal["platt", "none"] = "platt"

    def __post_init__(self) -> None:
        object.__setattr__(self, "max_depth", _check_lightgbm_max_depth(self.max_depth))
        object.__setattr__(
            self,
            "min_child_weight",
            _check_min_child_weight("LightGBM", self.min_child_weight),
        )
        _check_rules(
            self,
            {
                "n_trees": _COUNT,
                "num_leaves": _Rule(whole=True, low=2),
                "learning_rate": _SHARE,
                "min_child_samples": _COUNT,
                "reg_lambda": _NON_NEGATIVE,
                "subsample": _SHARE,
                "colsample_bytree": _SHARE,
                "max_bin": _MAX_BIN,
                "early_stopping_rounds": _COUNT._replace(searchable=False),
                "bagging_folds": _COUNT._replace(searchable=False),
            },
        )
        _check_binary_tree_calibration("LightGBM", self.calibrate, self.bagging_folds)

    def default_preprocessing(self) -> Sequence[PreprocessingStep]:
        """Return rare-feature removal and exact-duplicate deduplication."""
        return _TREE_PREPROCESSING

    def fit(self, training: TrainingData) -> FittedEstimator:
        """Fit binary gradient-boosted trees with LightGBM; see `Estimator.fit`."""
        from prognos._backends.lightgbm import fit_lightgbm

        return fit_lightgbm(self, training)

    def load_fitted(self, directory: str | os.PathLike[str]) -> FittedEstimator:
        """Read trees written by ``save``; see `Estimator.load_fitted`."""
        from prognos._backends.lightgbm import load_lightgbm

        return load_lightgbm(directory)

    def with_rounds(self, rounds: int) -> LightGBM:
        """Return a copy capped at ``rounds`` trees for unbagged early-stopping refit.

        When ``bagging_folds >= 2``, each internal bag runs its own nested early stopping
        up to ``n_trees``, so ``self`` is returned unchanged.
        """
        if self.bagging_folds >= 2:
            return self
        bound = int(self.n_trees) if isinstance(self.n_trees, int) else rounds
        return _replace(self, n_trees=max(1, min(int(rounds), bound)))


def _check_max_person_periods(owner: str, value: object) -> int | None:
    if value is None:
        return None
    if not _is_int(value) or not isinstance(value, int) or value < 1:
        _fail(
            owner,
            "max_person_periods",
            "must be None or a whole number at least 1",
            "max_person_periods caps the expanded person-period rows before exact subsampling.",
            "Pass None (exact full expansion) or a positive integer such as 5_000_000.",
            value,
        )
    assert isinstance(value, int)
    return int(value)


@dataclass(frozen=True, slots=True, kw_only=True)
class SurvivalXGBoost(Estimator):
    """Survival gradient-boosted trees, fitted by XGBoost. Needs ``prognos[xgboost]``.

    Models time-to-event outcomes and predicts cumulative risk at any horizon within the
    fitted follow-up window ``[1, max_day]``. Default preprocessing:
    ``RemoveRareCovariates()``, followed by
    ``RemoveRedundantCovariates(one_hot=False, duplicates=True)``.

    Supports four survival formulations via ``method``:

    - ``"cox"`` (default): exact ``O(N + T_max)`` day-bucketed Breslow Cox partial
      likelihood on unexpanded patient rows with a Breslow baseline hazard. Validation
      slope and O/E baseline recalibration apply when a validation set is supplied
      (e.g., CV folds), while the final full-data refit uses the training Breslow
      baseline (and can be recalibrated with ``pg.recalibrate(...)``).
    - ``"dct"`` (non-proportional hazards): unexpanded ``N``-row vector-leaf
      (``multi_output_tree``) smooth DCT-II piecewise-exponential Poisson survival across
      ``n_intervals`` intervals with ``n_basis`` cosine basis functions.
    - ``"discrete"`` (MEDS-Tab SurvPE): partitions ``(0, max_day]`` into ``n_intervals``
      intervals, appends interval midpoint and log-width features, and fits binary
      logistic trees for the discrete conditional hazard ``h_k(x)``.
    - ``"poisson"`` (piecewise-exponential): uses the same intervals with exact
      continuous-time exposure offset ``log(delta_{i,k})`` under Poisson loss.

    When total person-period rows exceed ``max_person_periods`` (for ``"discrete"`` and
    ``"poisson"``), 100% of event rows are retained and non-event rows are subsampled at
    rate ``q`` with exact likelihood correction (``-log(q)`` logistic offset or ``1/q``
    Horvitz-Thompson Poisson weights).

    Args:
        method: Survival objective: ``"cox"`` (default), ``"dct"``, ``"discrete"``, or
            ``"poisson"``.
        n_intervals: Number of follow-up intervals for ``"dct"``, ``"discrete"``, and
            ``"poisson"``.
        n_basis: Number of DCT-II cosine basis coefficients (``1..10``) for
            ``method="dct"`` (default ``3``).
        binning: How interval boundaries are chosen: ``"quantile"`` (event-time quantiles,
            default) or ``"uniform"`` (equal-width day bins).
        max_person_periods: Maximum person-period rows before exact non-event subsampling,
            or ``None`` for exact full expansion. Defaults to ``5_000_000``.
        n_trees: Upper limit on the number of trees; early stopping may use fewer.
        max_depth: Maximum depth of a tree.
        learning_rate: Shrinkage applied to each tree.
        min_child_weight: Minimum total weight in a leaf.
        reg_lambda: L2 leaf weight regularisation.
        subsample: Share of rows used for each tree.
        colsample_bytree: Share of features considered for each tree.
        colsample_bynode: Share of features considered at each split node (default ``0.2``).
        max_bin: Maximum histogram bins per continuous/count feature (default ``64``).
        device: Training device: ``"cpu"`` (default), ``"auto"``, ``"cuda"``, or
            ``"cuda:<index>"`` (with upfront ELLPACK VRAM guard and CPU fallback).
        early_stopping_rounds: Stop when the validation score has not improved for this
            many trees.
    """

    outcome_type: ClassVar[OutcomeType] = "survival"
    parallel_folds: ClassVar[bool] = True
    validation_fraction: ClassVar[float] = 0.1

    method: Literal["discrete", "poisson", "cox", "dct"] = "cox"
    n_intervals: int = 10
    n_basis: int = field(default=3, metadata={"omit_if_default": True})
    binning: Literal["quantile", "uniform"] = "quantile"
    max_person_periods: int | None = 5_000_000
    n_trees: int | Search[int] = 300
    max_depth: int | Search[int] = Choice((4, 6))
    learning_rate: float | Search[float] = 0.05
    min_child_weight: float | Search[float] = 1.0
    reg_lambda: float | Search[float] = Choice((1.0, 5.0))
    subsample: float | Search[float] = 1.0
    colsample_bytree: float | Search[float] = 1.0
    colsample_bynode: float | Search[float] = 0.2
    max_bin: int = 64
    device: str = field(default="cpu", metadata={"omit_if_default": True})
    early_stopping_rounds: int = 25

    def __post_init__(self) -> None:
        _check_choice(
            "SurvivalXGBoost", "method", self.method, ("discrete", "poisson", "cox", "dct")
        )
        _check_choice("SurvivalXGBoost", "binning", self.binning, ("quantile", "uniform"))
        object.__setattr__(
            self,
            "max_person_periods",
            _check_max_person_periods("SurvivalXGBoost", self.max_person_periods),
        )
        object.__setattr__(self, "device", _check_xgboost_device("SurvivalXGBoost", self.device))
        _check_rules(
            self,
            {
                "n_intervals": _COUNT._replace(searchable=False),
                "n_basis": _Rule(whole=True, low=1, high=10, searchable=False),
                "n_trees": _COUNT,
                "max_depth": _COUNT,
                "learning_rate": _SHARE,
                "min_child_weight": _NON_NEGATIVE,
                "reg_lambda": _NON_NEGATIVE,
                "subsample": _SHARE,
                "colsample_bytree": _SHARE,
                "colsample_bynode": _SHARE,
                "max_bin": _MAX_BIN,
                "early_stopping_rounds": _COUNT._replace(searchable=False),
            },
        )

    def default_preprocessing(self) -> Sequence[PreprocessingStep]:
        """Return rare-feature removal and exact-duplicate deduplication."""
        return _TREE_PREPROCESSING

    def fit(self, training: TrainingData) -> FittedEstimator:
        """Fit survival gradient-boosted trees with XGBoost; see `Estimator.fit`."""
        from prognos._backends.survival_boosting import fit_survival_xgboost

        return fit_survival_xgboost(self, training)

    def load_fitted(self, directory: str | os.PathLike[str]) -> FittedEstimator:
        """Read survival trees written by ``save``; see `Estimator.load_fitted`."""
        from prognos._backends.survival_boosting import load_survival_xgboost

        return load_survival_xgboost(directory)

    def with_rounds(self, rounds: int) -> SurvivalXGBoost:
        """Return a copy capped at ``rounds`` trees for early-stopping refit."""
        bound = int(self.n_trees) if isinstance(self.n_trees, int) else rounds
        return _replace(self, n_trees=max(1, min(int(rounds), bound)))


@dataclass(frozen=True, slots=True, kw_only=True)
class SurvivalLightGBM(Estimator):
    """Survival gradient-boosted decision trees, fitted by LightGBM. Needs ``prognos[lightgbm]``.

    Models time-to-event outcomes and predicts cumulative risk at any horizon within the
    fitted follow-up window ``[1, max_day]``. Default preprocessing:
    ``RemoveRareCovariates()``, followed by
    ``RemoveRedundantCovariates(one_hot=False, duplicates=True)``.

    Supports ``method="cox"`` (default, exact ``O(N + T_max)`` day-bucketed Breslow Cox
    partial likelihood on unexpanded patient rows with a Breslow baseline hazard),
    ``method="discrete"`` (MEDS-Tab SurvPE discrete-time conditional hazard), and
    ``method="poisson"`` (piecewise-exponential hazard with exact continuous-time
    exposure offset). For ``method="cox"``, validation slope and O/E baseline
    recalibration apply when a validation set is supplied (e.g., CV folds), while the
    final full-data refit uses the training Breslow baseline (and can be recalibrated
    with ``pg.recalibrate(...)``). For ``"discrete"`` and ``"poisson"``, non-event
    person-period rows are subsampled with exact likelihood correction when total
    expanded rows exceed ``max_person_periods``.

    Args:
        method: Survival objective: ``"cox"`` (default), ``"discrete"``, or ``"poisson"``.
        n_intervals: Number of follow-up intervals for ``"discrete"`` and ``"poisson"``.
        binning: How interval boundaries are chosen: ``"quantile"`` (event-time quantiles,
            default) or ``"uniform"`` (equal-width day bins).
        max_person_periods: Maximum person-period rows before exact non-event subsampling,
            or ``None`` for exact full expansion. Defaults to ``5_000_000``.
        n_trees: Upper limit on the number of trees; early stopping may use fewer.
        num_leaves: Maximum number of leaves in one tree.
        max_depth: Maximum depth of a tree (``None`` means unlimited).
        learning_rate: Shrinkage applied to each tree.
        min_child_samples: Minimum number of rows in one leaf.
        min_child_weight: Minimum total Hessian weight in a leaf
            (``min_sum_hessian_in_leaf``).
        reg_lambda: L2 leaf weight regularization (``lambda_l2``).
        subsample: Share of rows bagged for each tree iteration.
        colsample_bytree: Share of features considered for each tree.
        max_bin: Maximum histogram bins per continuous/count feature (default ``63``).
        early_stopping_rounds: Stop when the validation score has not improved for this
            many trees.
    """

    outcome_type: ClassVar[OutcomeType] = "survival"
    # LightGBM's C++ library / OpenMP pool is unsafe under concurrent in-process
    # threads (observed signal crashes and 3x RSS spikes on wide MIMIC matrices).
    parallel_folds: ClassVar[bool] = False
    validation_fraction: ClassVar[float] = 0.1

    method: Literal["discrete", "poisson", "cox"] = "cox"
    n_intervals: int = 10
    binning: Literal["quantile", "uniform"] = "quantile"
    max_person_periods: int | None = 5_000_000
    n_trees: int | Search[int] = 300
    num_leaves: int | Search[int] = Choice((15, 31, 63))
    max_depth: int | Search[int | None] | None = None
    learning_rate: float | Search[float] = 0.05
    min_child_samples: int | Search[int] = 20
    min_child_weight: float | Search[float] = 1.0
    reg_lambda: float | Search[float] = Choice((1.0, 5.0))
    subsample: float | Search[float] = 1.0
    colsample_bytree: float | Search[float] = 1.0
    max_bin: int = 63
    early_stopping_rounds: int = 25

    def __post_init__(self) -> None:
        _check_choice("SurvivalLightGBM", "method", self.method, ("discrete", "poisson", "cox"))
        _check_choice("SurvivalLightGBM", "binning", self.binning, ("quantile", "uniform"))
        object.__setattr__(
            self,
            "max_person_periods",
            _check_max_person_periods("SurvivalLightGBM", self.max_person_periods),
        )
        object.__setattr__(
            self,
            "max_depth",
            _check_lightgbm_max_depth(self.max_depth, owner="SurvivalLightGBM"),
        )
        _check_rules(
            self,
            {
                "n_intervals": _COUNT._replace(searchable=False),
                "n_trees": _COUNT,
                "num_leaves": _Rule(whole=True, low=2),
                "learning_rate": _SHARE,
                "min_child_samples": _COUNT,
                "min_child_weight": _NON_NEGATIVE,
                "reg_lambda": _NON_NEGATIVE,
                "subsample": _SHARE,
                "colsample_bytree": _SHARE,
                "max_bin": _MAX_BIN,
                "early_stopping_rounds": _COUNT._replace(searchable=False),
            },
        )

    def default_preprocessing(self) -> Sequence[PreprocessingStep]:
        """Return rare-feature removal and exact-duplicate deduplication."""
        return _TREE_PREPROCESSING

    def fit(self, training: TrainingData) -> FittedEstimator:
        """Fit survival gradient-boosted trees with LightGBM; see `Estimator.fit`."""
        from prognos._backends.survival_boosting import fit_survival_lightgbm

        return fit_survival_lightgbm(self, training)

    def load_fitted(self, directory: str | os.PathLike[str]) -> FittedEstimator:
        """Read survival trees written by ``save``; see `Estimator.load_fitted`."""
        from prognos._backends.survival_boosting import load_survival_lightgbm

        return load_survival_lightgbm(directory)

    def with_rounds(self, rounds: int) -> SurvivalLightGBM:
        """Return a copy capped at ``rounds`` trees for early-stopping refit."""
        bound = int(self.n_trees) if isinstance(self.n_trees, int) else rounds
        return _replace(self, n_trees=max(1, min(int(rounds), bound)))


@dataclass(frozen=True, slots=True, kw_only=True)
class _TorchEstimator(Estimator):
    """Training options shared by the neural networks."""

    validation_fraction: ClassVar[float] = 0.1

    epochs: int = 30
    batch_size: int | Search[int] = 512
    learning_rate: float | Search[float] | Literal["auto"] = "auto"
    weight_decay: float | Search[float] = 1e-5
    patience: int = 4
    device: str = "auto"

    def default_preprocessing(self) -> Sequence[PreprocessingStep]:
        """Return ``RemoveRareCovariates()``, ``Normalize()``, ``Impute()``."""
        return _NEURAL_PREPROCESSING

    def fit(self, training: TrainingData) -> FittedEstimator:
        """Fit the neural network with PyTorch; see `Estimator.fit`."""
        from prognos._backends.torch_backend import fit_torch

        return fit_torch(self, training)

    def load_fitted(self, directory: str | os.PathLike[str]) -> FittedEstimator:
        """Read weights written by ``save``; see `Estimator.load_fitted`."""
        from prognos._backends.torch_backend import load_torch

        arch_map: dict[str, Literal["mlp", "resnet", "transformer"]] = {
            "MLP": "mlp",
            "ResNet": "resnet",
            "Transformer": "transformer",
        }
        return load_torch(directory, expected_arch=arch_map.get(type(self).__name__))

    def with_rounds(self, rounds: int) -> _TorchEstimator:
        """Return a copy capped at ``rounds`` epochs for early-stopping refit."""
        return _replace(self, epochs=max(1, min(int(rounds), int(self.epochs))))


def _check_torch(estimator: _TorchEstimator, rules: Mapping[str, _Rule]) -> None:
    """Check the training options shared by the neural networks, then ``rules``."""
    owner = type(estimator).__name__
    if estimator.learning_rate != "auto":
        value = _check_hyperparameter(owner, "learning_rate", estimator.learning_rate, _POSITIVE)
        object.__setattr__(estimator, "learning_rate", value)
    if not isinstance(estimator.device, str) or not estimator.device:
        _fail(
            owner,
            "device",
            "must be a PyTorch device name or 'auto'",
            "It says where to train.",
            "Pass a device such as 'cpu' or 'cuda:0', or 'auto'.",
            estimator.device,
        )
    _check_rules(
        estimator,
        {
            "epochs": _COUNT._replace(searchable=False),
            "batch_size": _COUNT,
            "weight_decay": _NON_NEGATIVE,
            "patience": _COUNT._replace(searchable=False),
            **rules,
        },
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class MLP(_TorchEstimator):
    """A multilayer perceptron over embedded covariates. Needs ``prognos[torch]``.

    Default preprocessing: ``RemoveRareCovariates()``, ``Normalize()``, ``Impute()``.

    Args:
        layers: Number of hidden layers.
        hidden_size: Width of each hidden layer.
        embedding_size: Size of the covariate embedding.
        dropout: Dropout rate.
        epochs: Upper limit on passes over the training data.
        batch_size: Rows per batch.
        learning_rate: Step size. ``"auto"`` runs a learning-rate range test on the
            training rows before fitting; it is not a search.
        weight_decay: Weight decay.
        patience: Stop when the validation loss has not improved for this many epochs.
            During the search, 10% of the training rows are set aside, by person, as
            validation rows; the final model is fitted on all training rows for the
            median best number of epochs.
        device: Where to train: any PyTorch device string, such as ``"cpu"``,
            ``"cuda:1"`` or ``"mps"``. ``"auto"`` uses a GPU if one is available.
    """

    layers: int | Search[int] = 3
    hidden_size: int | Search[int] = 256
    embedding_size: int | Search[int] = 128
    dropout: float | Search[float] = 0.1

    def __post_init__(self) -> None:
        _check_torch(
            self,
            {
                "layers": _COUNT,
                "hidden_size": _COUNT,
                "embedding_size": _COUNT,
                "dropout": _DROPOUT,
            },
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class ResNet(_TorchEstimator):
    """A residual network over embedded covariates. Needs ``prognos[torch]``.

    Default preprocessing: ``RemoveRareCovariates()``, ``Normalize()``, ``Impute()``.

    Args:
        blocks: Number of residual blocks.
        hidden_size: Width of each block.
        hidden_factor: Expansion factor inside a block.
        embedding_size: Size of the covariate embedding.
        residual_dropout: Dropout on the residual connection.
        hidden_dropout: Dropout inside a block.
        epochs: See `MLP`.
        batch_size: See `MLP`.
        learning_rate: See `MLP`.
        weight_decay: See `MLP`.
        patience: See `MLP`.
        device: See `MLP`.
    """

    blocks: int | Search[int] = 6
    hidden_size: int | Search[int] = 512
    hidden_factor: int | Search[int] = 2
    embedding_size: int | Search[int] = 256
    residual_dropout: float | Search[float] = 0.1
    hidden_dropout: float | Search[float] = 0.4

    def __post_init__(self) -> None:
        _check_torch(
            self,
            {
                "blocks": _COUNT,
                "hidden_size": _COUNT,
                "hidden_factor": _COUNT,
                "embedding_size": _COUNT,
                "residual_dropout": _DROPOUT,
                "hidden_dropout": _DROPOUT,
            },
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class Transformer(_TorchEstimator):
    """A Transformer over covariates as tokens. Needs ``prognos[torch]``.

    Each covariate is a token. A token's embedding is the embedding of its covariate
    multiplied by its value, so a binary covariate contributes its embedding and a
    numeric one a scaled embedding. With covariates from ``Events``, the day offset of
    each event is added as a sinusoidal time embedding; otherwise the covariates are
    treated as an unordered set. Default preprocessing: ``RemoveRareCovariates()``,
    ``Normalize()``, ``Impute()``.

    Args:
        blocks: Number of Transformer blocks.
        token_size: Size of each token embedding. Must be divisible by ``heads``; this
            is checked at construction for single values.
        heads: Number of attention heads.
        attention_dropout: Dropout on attention weights.
        feedforward_dropout: Dropout in the feed-forward layers.
        max_events: Longest event sequence per person. The most recent events are kept;
            covariates without a date are always kept.
        epochs: See `MLP`.
        batch_size: See `MLP`.
        learning_rate: See `MLP`.
        weight_decay: See `MLP`.
        patience: See `MLP`.
        device: See `MLP`.
    """

    blocks: int | Search[int] = 3
    token_size: int | Search[int] = 192
    heads: int | Search[int] = 8
    attention_dropout: float | Search[float] = 0.2
    feedforward_dropout: float | Search[float] = 0.1
    max_events: int | Search[int] = 256

    def __post_init__(self) -> None:
        _check_torch(
            self,
            {
                "blocks": _COUNT,
                "token_size": _COUNT,
                "heads": _COUNT,
                "attention_dropout": _DROPOUT,
                "feedforward_dropout": _DROPOUT,
                "max_events": _COUNT,
            },
        )
        token_sizes = (
            self.token_size.values if isinstance(self.token_size, Choice) else (self.token_size,)
        )
        head_counts = self.heads.values if isinstance(self.heads, Choice) else (self.heads,)
        if all(isinstance(t, int) for t in token_sizes) and all(
            isinstance(h, int) for h in head_counts
        ):
            for t in token_sizes:
                for h in head_counts:
                    assert isinstance(t, int) and isinstance(h, int)
                    if t % h:
                        raise SpecError(
                            message(
                                f"Transformer.token_size {t} is not divisible by heads {h}.",
                                "Each attention head takes an equal share of the token embedding.",
                                "Choose token_size values that are multiples of every candidate "
                                "heads value.",
                                (t, h),
                            )
                        )


@dataclass(frozen=True, slots=True)
class SklearnClassifier(Estimator):
    """Use any scikit-learn classifier that has ``predict_proba``.

    The classifier is cloned for every fit and receives a SciPy CSR matrix. Models fitted
    this way are for local comparison: they are saved with ``skops`` and cannot be part
    of a study sent to other sites (``Study.save`` raises ``SpecError``). A study that
    uses one can still be run locally without saving it. Needs the ``prognos[sklearn]``
    extra. No default preprocessing.

    Args:
        classifier: An unfitted scikit-learn classifier.
        search: Candidate values for the classifier's hyperparameters, by parameter
            name, tuned like the built-in models.

    Example:
        >>> import prognos as pg
        >>> from sklearn.ensemble import RandomForestClassifier  # doctest: +SKIP
        >>> estimator = pg.SklearnClassifier(  # doctest: +SKIP
        ...     RandomForestClassifier(n_estimators=200),
        ...     search={"max_depth": pg.Choice([4, 8, 16])},
        ... )
    """

    classifier: SklearnLike
    search: Mapping[str, Search[Any]] | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if isinstance(self.classifier, type):
            _fail(
                "SklearnClassifier",
                "classifier",
                "must be an unfitted classifier instance, not a class",
                "Instantiate the classifier with its hyperparameters before wrapping it.",
                "Pass an instance such as RandomForestClassifier(n_estimators=200).",
                self.classifier,
            )
        for method in ("fit", "predict_proba", "get_params", "set_params"):
            if not callable(getattr(self.classifier, method, None)):
                _fail(
                    "SklearnClassifier",
                    "classifier",
                    f"has no {method} method",
                    "prognos uses the scikit-learn API: fit, predict_proba, get_params and "
                    "set_params.",
                    "Pass an unfitted scikit-learn classifier that has predict_proba.",
                    self.classifier,
                )
        if self.search is None:
            return
        if not isinstance(self.search, Mapping):
            _fail(
                "SklearnClassifier",
                "search",
                "must map parameter names to searches",
                "Each entry gives the candidates of one hyperparameter of the classifier.",
                "Pass a dict such as {'max_depth': Choice([4, 8])}.",
                self.search,
            )
        for key, value in self.search.items():
            if not isinstance(key, str) or not isinstance(value, Search):
                _fail(
                    "SklearnClassifier",
                    "search",
                    "must map parameter names to Choice, Uniform or LogUniform values",
                    "Each entry gives the candidates of one hyperparameter of the classifier.",
                    "Use the parameter name as key and a search as value.",
                    {key: value},
                )
        known_params = set(self.classifier.get_params(deep=True))
        unknown_params = sorted(set(self.search) - known_params)
        if unknown_params:
            raise SpecError(
                message(
                    f"SklearnClassifier.search names unknown parameter(s) {unknown_params}.",
                    "Search keys must be parameters accepted by classifier.get_params(deep=True).",
                    "Use valid parameter names for the wrapped classifier.",
                    unknown_params,
                )
            )
        object.__setattr__(self, "search", MappingProxyType(dict(self.search)))

    def __hash__(self) -> int:
        items = None if self.search is None else tuple(sorted(self.search.items()))
        return hash((self.classifier, items))

    def fit(self, training: TrainingData) -> FittedEstimator:
        """Clone and fit the classifier; see `Estimator.fit`."""
        from prognos._backends.sklearn import fit_sklearn

        return fit_sklearn(self, training)

    def load_fitted(self, directory: str | os.PathLike[str]) -> FittedEstimator:
        """Read a local classifier saved with ``skops``; see `Estimator.load_fitted`."""
        from prognos._backends.sklearn import load_sklearn

        return load_sklearn(directory)

    def search_space(self) -> dict[str, Search[Any]]:
        """Return the ``search`` hyperparameter mapping for tuning."""
        return dict(self.search) if self.search else {}

    def apply_params(self, values: Mapping[str, Any]) -> SklearnClassifier:
        """Return a cloned ``SklearnClassifier`` with ``values`` applied."""
        from prognos._backends.sklearn import clone_sklearn

        return SklearnClassifier(clone_sklearn(self.classifier, values), search=None)


@register("prognos.FromCoefficients")
@dataclass(frozen=True, slots=True, kw_only=True)
class _FromCoefficients(Estimator):
    """The specification of a model built by ``Model.from_coefficients``. Internal.

    A model needs a specification that its directory names by a registered name
    (ADR 0010 and ADR 0013). This one says how the weighted sum becomes a risk; the
    weights themselves are the fitted state, saved with the model. There is nothing to
    fit, so `fit` refuses.

    Args:
        link: ``"logistic"``, ``"identity"`` or ``"points"`` (a score looked up in a
            table of risks). ``"cox"`` belongs to the subclass
            `_FromCoxCoefficients`, whose outcome type is survival.
    """

    link: Literal["logistic", "identity", "points", "cox"] = "logistic"

    def __post_init__(self) -> None:
        _check_choice("FromCoefficients", "link", self.link, ("logistic", "identity", "points"))

    def fit(self, training: TrainingData) -> FittedEstimator:
        """Refuse: a model from published coefficients is not fitted."""
        raise SpecError(
            message(
                "A model built from published coefficients cannot be fitted.",
                "Its coefficients were given, not learned; fitting it again would need "
                "an estimator with hyperparameters.",
                "Use the model as it is, recalibrate it with prognos.recalibrate, or fit "
                "another estimator such as LogisticRegression on the same covariates.",
                self,
            )
        )

    def load_fitted(self, directory: str | os.PathLike[str]) -> FittedEstimator:
        """Read the coefficients written by ``save``; see `Estimator.load_fitted`."""
        from prognos._backends.coefficients import load_coefficients

        fitted = load_coefficients(directory)
        if fitted.link != self.link:
            raise DataError(
                message(
                    f"The saved coefficients use link {fitted.link!r}, not {self.link!r}.",
                    "The fitted estimator state must match the estimator specification.",
                    "Load the matching model directory, or save the model again.",
                    {"expected": self.link, "found": fitted.link},
                )
            )
        return fitted


@register("prognos.FromCoxCoefficients")
@dataclass(frozen=True, slots=True, kw_only=True)
class _FromCoxCoefficients(_FromCoefficients):
    """The specification of a Cox model built by ``Model.from_coefficients``. Internal.

    A model's outcome type is a property of its specification's class, so the Cox link,
    whose risks are by horizon, has a class of its own. Its ``link`` is always
    ``"cox"``; the weights and the cumulative baseline hazard are the fitted state.
    """

    outcome_type: ClassVar[OutcomeType] = "survival"

    def __post_init__(self) -> None:
        _check_choice("FromCoxCoefficients", "link", self.link, ("cox",))
