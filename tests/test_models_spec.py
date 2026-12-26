"""Built-in estimators: hyperparameter validation, default preprocessing and JSON."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

import prognos as pg
from prognos import _codec
from prognos._errors import SpecError
from prognos._tuning import Choice, LogUniform, Uniform
from prognos.extend import Estimator
from prognos.models import (
    MLP,
    CoxRegression,
    LightGBM,
    LogisticRegression,
    ResNet,
    SklearnClassifier,
    SurvivalLightGBM,
    SurvivalXGBoost,
    Transformer,
    XGBoost,
)
from prognos.preprocessing import Impute, Normalize, RemoveRareCovariates


def assert_four_parts(error: SpecError) -> None:
    text = str(error)
    assert text.count(". ") >= 3
    assert " Got " in text
    assert text.endswith(".")


class FakeClassifier:
    def fit(self, X: object, y: object) -> FakeClassifier:
        return self

    def predict_proba(self, X: object) -> object:
        return X

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        return {"max_depth": None}

    def set_params(self, **params: object) -> FakeClassifier:
        return self


BAD: dict[str, Callable[[], object]] = {
    "logistic_penalty_unknown": lambda: LogisticRegression(penalty="elastic"),  # type: ignore[arg-type]
    "logistic_variance_zero": lambda: LogisticRegression(variance=0.0),
    "logistic_variance_negative_in_choice": lambda: LogisticRegression(
        variance=Choice([1.0, -1.0])
    ),
    "logistic_variance_range_through_zero": lambda: LogisticRegression(variance=Uniform(-1, 1)),
    "logistic_variance_not_number": lambda: LogisticRegression(variance="1"),  # type: ignore[arg-type]
    "logistic_tolerance_zero": lambda: LogisticRegression(tolerance=0.0),
    "logistic_tolerance_searched": lambda: LogisticRegression(tolerance=Choice([1e-6, 1e-7])),  # type: ignore[arg-type]
    "logistic_max_iterations_zero": lambda: LogisticRegression(max_iterations=0),
    "logistic_max_iterations_bool": lambda: LogisticRegression(max_iterations=True),
    "cox_variance_infinite": lambda: CoxRegression(variance=float("inf")),
    "cox_penalty_unknown": lambda: CoxRegression(penalty="l1"),  # type: ignore[arg-type]
    "boosting_n_trees_zero": lambda: XGBoost(n_trees=0),
    "boosting_max_depth_float": lambda: XGBoost(max_depth=4.0),  # type: ignore[arg-type]
    "boosting_max_depth_uniform": lambda: XGBoost(max_depth=Uniform(2, 8)),  # type: ignore[arg-type]
    "boosting_learning_rate_above_one": lambda: XGBoost(learning_rate=1.5),
    "boosting_min_child_weight_negative": lambda: XGBoost(min_child_weight=-1.0),
    "boosting_subsample_zero": lambda: XGBoost(subsample=0.0),
    "boosting_colsample_bynode_zero": lambda: XGBoost(colsample_bynode=0.0),
    "boosting_colsample_bynode_above_one": lambda: XGBoost(colsample_bynode=1.2),
    "boosting_max_bin_one": lambda: XGBoost(max_bin=1),
    "boosting_max_bin_searched": lambda: XGBoost(max_bin=Choice([64, 256])),  # type: ignore[arg-type]
    "boosting_device_empty": lambda: XGBoost(device=""),
    "boosting_device_unknown": lambda: XGBoost(device="mps"),
    "boosting_device_negative_cuda": lambda: XGBoost(device="cuda:-1"),
    "boosting_early_stopping_zero": lambda: XGBoost(early_stopping_rounds=0),
    "lightgbm_max_bin_one": lambda: LightGBM(max_bin=1),
    "lightgbm_max_bin_searched": lambda: LightGBM(max_bin=Choice([63, 255])),  # type: ignore[arg-type]
    "survival_boosting_colsample_bynode_zero": lambda: SurvivalXGBoost(colsample_bynode=0.0),
    "survival_boosting_max_bin_one": lambda: SurvivalXGBoost(max_bin=1),
    "survival_boosting_device_unknown": lambda: SurvivalXGBoost(device="gpu"),
    "survival_lightgbm_max_bin_one": lambda: SurvivalLightGBM(max_bin=1),
    "mlp_epochs_zero": lambda: MLP(epochs=0),
    "mlp_batch_size_zero": lambda: MLP(batch_size=0),
    "mlp_learning_rate_text": lambda: MLP(learning_rate="fast"),  # type: ignore[arg-type]
    "mlp_learning_rate_zero": lambda: MLP(learning_rate=0.0),
    "mlp_weight_decay_negative": lambda: MLP(weight_decay=-1e-5),
    "mlp_patience_zero": lambda: MLP(patience=0),
    "mlp_device_empty": lambda: MLP(device=""),
    "mlp_layers_zero": lambda: MLP(layers=0),
    "mlp_dropout_one": lambda: MLP(dropout=1.0),
    "resnet_hidden_factor_zero": lambda: ResNet(hidden_factor=0),
    "resnet_hidden_dropout_negative": lambda: ResNet(hidden_dropout=-0.1),
    "transformer_token_size_not_divisible_by_heads": lambda: Transformer(token_size=100, heads=8),
    "transformer_search_token_size_not_divisible_by_heads": lambda: Transformer(
        token_size=Choice([100, 192]), heads=8
    ),
    "transformer_max_events_zero": lambda: Transformer(max_events=0),
    "transformer_attention_dropout_one": lambda: Transformer(attention_dropout=1.0),
    "sklearn_without_predict_proba": lambda: SklearnClassifier(object()),  # type: ignore[arg-type]
    "sklearn_search_not_search": lambda: SklearnClassifier(
        FakeClassifier(),
        search={"depth": [4, 8]},  # type: ignore[dict-item]
    ),
    "sklearn_search_unknown_param": lambda: SklearnClassifier(
        FakeClassifier(),
        search={"not_a_param": Choice([4, 8])},
    ),
}

GOOD: dict[str, Callable[[], object]] = {
    "logistic_defaults": lambda: LogisticRegression(),
    "logistic_ridge_fixed_variance": lambda: LogisticRegression(penalty="ridge", variance=0.1),
    "logistic_penalty_search": lambda: LogisticRegression(penalty=Choice(["lasso", "ridge"])),
    "cox_defaults": lambda: CoxRegression(),
    "cox_penalty_search": lambda: CoxRegression(penalty=Choice(["lasso", "ridge"])),
    "boosting_defaults": lambda: XGBoost(),
    "boosting_tier1_options": lambda: XGBoost(
        colsample_bynode=Choice([0.2, 0.5]), max_bin=64, device="cuda:0"
    ),
    "boosting_device_auto": lambda: XGBoost(device="auto"),
    "boosting_learning_rate_one": lambda: XGBoost(learning_rate=1.0),
    "boosting_min_child_weight_zero": lambda: XGBoost(min_child_weight=0.0),
    "boosting_n_trees_choice": lambda: XGBoost(n_trees=Choice([100, 300])),
    "lightgbm_tier1_options": lambda: LightGBM(max_bin=63),
    "survival_boosting_tier1_options": lambda: SurvivalXGBoost(
        colsample_bynode=0.2, max_bin=64, device="cuda:1"
    ),
    "survival_lightgbm_tier1_options": lambda: SurvivalLightGBM(max_bin=63),
    "mlp_defaults": lambda: MLP(),
    "mlp_learning_rate_value": lambda: MLP(learning_rate=1e-3, device="cpu"),
    "mlp_learning_rate_search": lambda: MLP(learning_rate=LogUniform(1e-4, 1e-2)),
    "mlp_dropout_zero": lambda: MLP(dropout=0.0),
    "resnet_defaults": lambda: ResNet(),
    "transformer_defaults": lambda: Transformer(),
    "transformer_divisible_search": lambda: Transformer(
        token_size=Choice([128, 192]), heads=Choice([4, 8])
    ),
    "sklearn_with_search": lambda: SklearnClassifier(
        FakeClassifier(), search={"max_depth": Choice([4, 8])}
    ),
}


@pytest.mark.parametrize("case", sorted(BAD))
def test_invalid_value_raises_spec_error_with_four_parts(case: str) -> None:
    with pytest.raises(SpecError) as caught:
        BAD[case]()
    assert_four_parts(caught.value)


@pytest.mark.parametrize("case", sorted(GOOD))
def test_valid_value_is_accepted(case: str) -> None:
    GOOD[case]()


def test_float_hyperparameters_are_stored_as_floats() -> None:
    estimator = XGBoost(learning_rate=Choice([1, 0.5]), subsample=1)
    assert estimator.learning_rate == Choice((1.0, 0.5))
    assert isinstance(estimator.subsample, float)
    assert _codec.spec_hash(estimator) == _codec.spec_hash(
        XGBoost(learning_rate=Choice([1.0, 0.5]), subsample=1.0)
    )


STANDARD = (RemoveRareCovariates(), Normalize(), Impute())


@pytest.mark.parametrize(
    "estimator",
    [MLP(), ResNet(), Transformer()],
    ids=lambda estimator: type(estimator).__name__,
)
def test_default_preprocessing_is_remove_rare_normalize_impute(estimator: Estimator) -> None:
    assert tuple(estimator.default_preprocessing()) == STANDARD


@pytest.mark.parametrize(
    "estimator",
    [LogisticRegression(), CoxRegression()],
    ids=lambda estimator: type(estimator).__name__,
)
def test_linear_default_preprocessing_matches_linear_preset(estimator: Estimator) -> None:
    assert tuple(estimator.default_preprocessing()) == pg.preprocessing.linear()


def test_logistic_regression_interactions_appends_screened_interactions() -> None:
    est = LogisticRegression(interactions=True)
    assert tuple(est.default_preprocessing()) == pg.preprocessing.linear_max()
    with pytest.raises(SpecError, match="interactions must be True or False"):
        LogisticRegression(interactions="yes")  # type: ignore[arg-type]


def test_tree_default_preprocessing_removes_rare_and_exact_duplicates() -> None:
    from prognos.preprocessing import RemoveRedundantCovariates

    expected = (
        RemoveRareCovariates(),
        RemoveRedundantCovariates(one_hot=False, duplicates=True),
    )
    for est in (XGBoost(), LightGBM(), SurvivalXGBoost(), SurvivalLightGBM()):
        assert tuple(est.default_preprocessing()) == expected


def test_sklearn_classifier_has_no_default_preprocessing() -> None:
    assert tuple(SklearnClassifier(FakeClassifier()).default_preprocessing()) == ()


def test_sklearn_classifier_cannot_be_encoded() -> None:
    with pytest.raises(SpecError):
        _codec.encode(SklearnClassifier(FakeClassifier()))


positive = st.floats(1e-6, 1e6)
share = st.floats(1e-3, 1.0)
dropout = st.floats(0.0, 0.9)
counts = st.integers(1, 1000)


def int_or_choice(values: st.SearchStrategy[int]) -> st.SearchStrategy[Any]:
    return values | st.lists(values, min_size=1, max_size=3, unique=True).map(Choice)


def float_or_search(values: st.SearchStrategy[float]) -> st.SearchStrategy[Any]:
    return values | st.lists(values, min_size=1, max_size=3, unique=True).map(Choice)


regressions = st.sampled_from([LogisticRegression, CoxRegression]).flatmap(
    lambda cls: st.builds(
        cls,
        penalty=st.sampled_from(["lasso", "ridge"]),
        variance=float_or_search(positive)
        | st.tuples(positive, st.floats(1.5, 100)).map(lambda t: LogUniform(t[0], t[0] * t[1])),
        tolerance=positive,
        max_iterations=counts,
    )
)
boosting = st.builds(
    XGBoost,
    n_trees=int_or_choice(counts),
    max_depth=int_or_choice(st.integers(1, 12)),
    learning_rate=float_or_search(share),
    min_child_weight=st.just("auto") | float_or_search(st.floats(0.0, 100.0)),
    reg_lambda=float_or_search(st.floats(0.0, 100.0)),
    subsample=float_or_search(share),
    colsample_bynode=float_or_search(share),
    max_bin=st.integers(2, 512),
    device=st.sampled_from(["cpu", "auto", "cuda", "cuda:0", "cuda:1"]),
    early_stopping_rounds=counts,
    bagging_folds=st.integers(2, 5),
    calibrate=st.sampled_from(["platt", "none"]),
)
mlps = st.builds(
    MLP,
    layers=int_or_choice(st.integers(1, 8)),
    hidden_size=int_or_choice(counts),
    dropout=float_or_search(dropout),
    learning_rate=st.just("auto") | float_or_search(positive),
    weight_decay=float_or_search(st.floats(0.0, 1.0)),
    device=st.sampled_from(["auto", "cpu", "cuda:1"]),
)
resnets = st.builds(
    ResNet,
    blocks=int_or_choice(st.integers(1, 8)),
    hidden_factor=int_or_choice(st.integers(1, 4)),
    residual_dropout=float_or_search(dropout),
)
transformers = st.builds(
    lambda heads, factor, events: Transformer(
        heads=heads, token_size=heads * factor, max_events=events
    ),
    st.integers(1, 16),
    st.integers(1, 32),
    int_or_choice(counts),
)


@given(st.one_of(regressions, boosting, mlps, resnets, transformers))
def test_estimator_round_trips_through_json_with_a_stable_hash(estimator: Estimator) -> None:
    rebuilt = _codec.decode(_codec.encode(estimator), Estimator)
    assert rebuilt == estimator
    assert _codec.spec_hash(rebuilt) == _codec.spec_hash(estimator)


def test_all_builtin_estimators_implement_fit() -> None:
    builtins = [
        LogisticRegression,
        CoxRegression,
        XGBoost,
        LightGBM,
        MLP,
        ResNet,
        Transformer,
        SklearnClassifier,
    ]
    for cls in builtins:
        assert cls.fit is not Estimator.fit


def test_an_extension_without_fit_says_what_to_write() -> None:
    import dataclasses

    @dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
    class Mine(Estimator):
        pass

    with pytest.raises(NotImplementedError, match=r"Mine does not implement fit\(\)"):
        Mine().fit(None)  # type: ignore[arg-type]


def test_tree_tier2_defaults_validation_and_codec() -> None:
    assert LightGBM.parallel_folds is False
    assert SurvivalLightGBM.parallel_folds is False

    xgb_def = XGBoost()
    assert xgb_def.max_depth == Choice((4, 6))
    assert xgb_def.learning_rate == 0.05
    assert xgb_def.min_child_weight == "auto"
    assert xgb_def.reg_lambda == Choice((1.0, 5.0, 20.0))
    assert xgb_def.colsample_bynode == 0.2
    assert xgb_def.max_bin == 64
    assert xgb_def.bagging_folds == 5
    assert xgb_def.calibrate == "platt"
    assert xgb_def.with_rounds(10) == xgb_def
    assert XGBoost(n_trees=100, bagging_folds=1, calibrate="none").with_rounds(10).n_trees == 10

    lgb_def = LightGBM()
    assert lgb_def.num_leaves == Choice((15, 31))
    assert lgb_def.learning_rate == 0.05
    assert lgb_def.min_child_weight == "auto"
    assert lgb_def.reg_lambda == Choice((1.0, 5.0, 20.0))
    assert lgb_def.max_bin == 63
    assert lgb_def.bagging_folds == 5
    assert lgb_def.calibrate == "platt"
    assert lgb_def.with_rounds(10) == lgb_def
    assert LightGBM(n_trees=100, bagging_folds=1, calibrate="none").with_rounds(10).n_trees == 10

    sxgb_def = SurvivalXGBoost()
    assert sxgb_def.method == "cox"
    assert sxgb_def.max_depth == Choice((4, 6))
    assert sxgb_def.learning_rate == 0.05
    assert sxgb_def.reg_lambda == Choice((1.0, 5.0))
    assert sxgb_def.colsample_bynode == 0.2
    assert sxgb_def.max_bin == 64

    slgb_def = SurvivalLightGBM()
    assert slgb_def.method == "cox"
    assert slgb_def.num_leaves == Choice((15, 31, 63))
    assert slgb_def.learning_rate == 0.05
    assert slgb_def.reg_lambda == Choice((1.0, 5.0))
    assert slgb_def.max_bin == 63

    # Validation of bagging_folds / calibrate / min_child_weight
    with pytest.raises(SpecError, match="bagging_folds >= 2"):
        XGBoost(bagging_folds=1, calibrate="platt")
    with pytest.raises(SpecError, match="bagging_folds >= 2"):
        LightGBM(bagging_folds=1, calibrate="platt")
    with pytest.raises(SpecError, match="calibrate"):
        XGBoost(calibrate="isotonic")  # type: ignore[arg-type]
    with pytest.raises(SpecError, match="bagging_folds"):
        XGBoost(bagging_folds=0, calibrate="none")
    with pytest.raises(SpecError, match="min_child_weight"):
        XGBoost(min_child_weight="invalid")  # type: ignore[arg-type]

    # Codec round-trip & omit_if_default on device / n_basis
    assert "device" not in _codec.encode(xgb_def)
    assert "n_basis" not in _codec.encode(sxgb_def)
    for spec in (
        xgb_def,
        XGBoost(
            colsample_bynode=0.25,
            max_bin=128,
            device="cuda:0",
            reg_lambda=10.0,
            bagging_folds=1,
            calibrate="none",
        ),
        lgb_def,
        LightGBM(max_bin=255, reg_lambda=2.0, min_child_weight=3.0, bagging_folds=3),
        sxgb_def,
        SurvivalXGBoost(method="dct", n_basis=2, reg_lambda=5.0, max_bin=64, device="auto"),
        slgb_def,
        SurvivalLightGBM(method="discrete", max_bin=255, reg_lambda=1.0),
    ):
        assert _codec.decode(_codec.encode(spec), Estimator) == spec
