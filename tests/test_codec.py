"""The JSON codec: type names, versioned files, the specification hash and register."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

import prognos as pg
from prognos import _codec
from prognos._errors import MissingDependencyError, SpecError
from prognos._persistence import _normalize_legacy_estimator_payload
from prognos._problem import Cohort, Problem, TimeAtRisk
from prognos._split import Split
from prognos.covariates import Concepts, CovariateAnalysis, Covariates, Demographics, Window
from prognos.extend import Estimator, register
from prognos.models import (
    LightGBM,
    LogisticRegression,
    SurvivalLightGBM,
    SurvivalXGBoost,
    XGBoost,
)
from prognos.preprocessing import Impute, PreprocessingStep, RemoveRareCovariates


def problem(**changes: object) -> Problem:
    arguments: dict[str, object] = {
        "target": Cohort(1),
        "outcome": Cohort(3),
        "time_at_risk": TimeAtRisk(1, 365),
    }
    arguments.update(changes)
    return Problem(**arguments)  # type: ignore[arg-type]


@register("codectest.Strength")
@dataclass(frozen=True, slots=True, kw_only=True)
class Strength(Estimator):
    strength: float = 1.0
    name: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class Unregistered(Estimator):
    strength: float = 1.0


def test_encode_writes_type_and_every_field_including_defaults() -> None:
    data = _codec.encode(LogisticRegression())
    assert data == {
        "type": "LogisticRegression",
        "penalty": "lasso",
        "variance": {"type": "LogUniform", "low": 0.001, "high": 10.0},
        "tolerance": 1e-6,
        "max_iterations": 5000,
    }


def test_encode_writes_tuples_as_lists_and_nested_specifications_as_objects() -> None:
    data = _codec.encode(Covariates([Demographics()], exclude_concepts=[1, 2]))
    assert data["exclude_concepts"] == [1, 2]
    assert data["analyses"][0]["type"] == "Demographics"


def test_encode_and_decode_handle_other_modules_dataclasses_generically() -> None:
    for value in (Split(), RemoveRareCovariates(), Impute()):
        assert _codec.decode(_codec.encode(value), type(value)) == value


def test_decode_fills_absent_fields_with_defaults() -> None:
    decoded = _codec.decode({"type": "XGBoost", "n_trees": 50}, XGBoost)
    assert decoded == XGBoost(n_trees=50)


def test_decode_unknown_type_raises_missing_dependency_naming_it() -> None:
    with pytest.raises(MissingDependencyError, match=r"otherlab\.Model"):
        _codec.decode({"type": "otherlab.Model"}, Estimator)


def test_decode_unknown_field_raises_spec_error() -> None:
    with pytest.raises(SpecError, match="colour"):
        _codec.decode({"type": "Window", "colour": "red"}, Window)


def test_decode_missing_required_field_raises_spec_error() -> None:
    with pytest.raises(SpecError, match="domain"):
        _codec.decode({"type": "Concepts"}, CovariateAnalysis)


def test_decode_wrong_expected_class_raises_spec_error() -> None:
    with pytest.raises(SpecError):
        _codec.decode(_codec.encode(Window()), Problem)


def test_decode_not_an_object_raises_spec_error() -> None:
    with pytest.raises(SpecError):
        _codec.decode([1, 2], Window)  # type: ignore[arg-type]


def test_decode_invalid_value_raises_spec_error_from_validation() -> None:
    with pytest.raises(SpecError, match="after the index date"):
        _codec.decode({"type": "Window", "start": -10, "end": 5}, Window)


def test_to_json_writes_schema_version() -> None:
    data = json.loads(_codec.to_json(problem(), kind="problem"))
    assert data["schema"] == "prognos.problem/1.0"


def test_from_json_refuses_newer_major_version_naming_it() -> None:
    text = problem().to_json().replace("prognos.problem/1.0", "prognos.problem/2.0")
    with pytest.raises(SpecError, match=r"2\.0"):
        Problem.from_json(text)


def test_from_json_refuses_newer_minor_version() -> None:
    text = problem().to_json().replace("prognos.problem/1.0", "prognos.problem/1.7")
    with pytest.raises(SpecError, match=r"1\.7"):
        Problem.from_json(text)


def test_from_json_accepts_current_minor_with_defaults_filled() -> None:
    text = json.dumps(
        {
            "schema": "prognos.problem/1.0",
            "type": "Problem",
            "target": {"type": "Cohort", "id": 1},
            "outcome": {"type": "Cohort", "id": 3},
            "time_at_risk": {"type": "TimeAtRisk", "start": 1, "end": 365},
        }
    )
    assert Problem.from_json(text) == problem()


def test_from_json_refuses_missing_schema() -> None:
    data = _codec.encode(problem())
    with pytest.raises(SpecError):
        Problem.from_json(json.dumps(data))


def test_from_json_refuses_text_that_is_not_json() -> None:
    with pytest.raises(SpecError):
        Problem.from_json("not json")


def test_hash_is_64_hex_characters() -> None:
    digest = _codec.spec_hash(problem())
    assert len(digest) == 64
    assert int(digest, 16) >= 0


def test_hash_ignores_names_at_every_level() -> None:
    named = problem(name="GI bleed", target=Cohort(1, name="Celecoxib new users"))
    assert _codec.spec_hash(named) == _codec.spec_hash(problem())
    covariates = Covariates([Concepts(domain="drug", name="drugs")])
    assert _codec.spec_hash(covariates) == _codec.spec_hash(Covariates([Concepts(domain="drug")]))


def test_hash_with_a_default_written_explicitly_is_the_same() -> None:
    explicit = problem(min_prior_observation=365, incomplete_follow_up="keep")
    assert _codec.spec_hash(explicit) == _codec.spec_hash(problem())
    decoded = _codec.decode({"type": "Window", "start": -365, "end": -1}, Window)
    assert _codec.spec_hash(decoded) == _codec.spec_hash(Window())


def test_hash_changes_when_a_value_changes() -> None:
    assert _codec.spec_hash(problem()) != _codec.spec_hash(problem(time_at_risk=TimeAtRisk(1, 730)))


def test_registered_extension_round_trips_under_its_name() -> None:
    data = _codec.encode(Strength(strength=2.0))
    assert data["type"] == "codectest.Strength"
    assert _codec.decode(data, Estimator) == Strength(strength=2.0)


def test_hash_ignores_name_field_of_extension() -> None:
    assert _codec.spec_hash(Strength(name="a")) == _codec.spec_hash(Strength(name="b"))


def test_register_same_class_twice_under_same_name_is_allowed() -> None:
    assert register("codectest.Strength")(Strength) is Strength


def test_register_name_taken_by_another_class_raises_spec_error() -> None:
    with pytest.raises(SpecError, match="already registered"):
        register("codectest.Strength")(Unregistered)


def test_register_second_name_for_the_same_class_raises_spec_error() -> None:
    with pytest.raises(SpecError):
        register("codectest.Other")(Strength)


def test_register_name_without_package_raises_spec_error() -> None:
    @dataclass(frozen=True)
    class Step(PreprocessingStep):
        pass

    with pytest.raises(SpecError, match=r"package\.Thing"):
        register("Step")(Step)


def test_encoding_an_unregistered_extension_raises_spec_error() -> None:
    with pytest.raises(SpecError, match="register"):
        _codec.encode(Unregistered())


def test_unregistered_extension_still_has_a_hash() -> None:
    assert _codec.spec_hash(Unregistered()) != _codec.spec_hash(Unregistered(strength=2.0))


def _synthetic_gbdt_data(seed: int = 17) -> pg.PredictionData:
    from datetime import date

    import pyarrow as pa

    from prognos._data import Attrition, AttritionStep, CovariateData
    from prognos._db.population import SEX_CATEGORIES, population_schema
    from prognos._provenance import capture_provenance

    rng = np.random.default_rng(seed)
    n = 120
    rows_arr: list[int] = []
    cols_arr: list[int] = []
    vals_arr: list[float] = []
    z = np.zeros(n, dtype=np.float64)
    for j, w in enumerate((0.9, -0.8, 0.5, -0.4)):
        mask = rng.random(n) < 0.45
        for i in np.flatnonzero(mask).tolist():
            rows_arr.append(i)
            cols_arr.append(j)
            vals_arr.append(1.0)
        z[mask] += w
    probs = 1.0 / (1.0 + np.exp(-(z - float(np.mean(z)))))
    outcome = rng.random(n) < probs
    cov_ids = [1, 2, 3, 4]
    ref = pa.table(
        {
            "covariate_id": pa.array(cov_ids, type=pa.int64()),
            "name": ["c1", "c2", "c3", "c4"],
            "analysis": ["bin"] * 4,
            "concept_id": pa.array(cov_ids, type=pa.int64()),
            "window_start": pa.array([-365] * 4, type=pa.int32()),
            "window_end": pa.array([-1] * 4, type=pa.int32()),
            "missing_means_zero": pa.array([True] * 4, type=pa.bool_()),
            "is_binary": pa.array([True] * 4, type=pa.bool_()),
        }
    )
    cov_table = pa.table(
        {
            "row_id": pa.array(rows_arr, type=pa.int32()),
            "covariate_id": pa.array([cov_ids[c] for c in cols_arr], type=pa.int64()),
            "value": pa.array(vals_arr, type=pa.float32()),
            "day_offset": pa.nulls(len(rows_arr), type=pa.int32()),
        }
    )
    cov_data = CovariateData._create(ref, n_rows=n, table=cov_table, all_cols_in_reference=True)
    sex_dict = pa.DictionaryArray.from_arrays(
        pa.array(np.arange(n, dtype=np.int8) % 2, type=pa.int8()),
        pa.array(SEX_CATEGORIES, type=pa.string()),
    )
    pop = pa.table(
        [
            pa.array(np.arange(n, dtype=np.int32), type=pa.int32()),
            pa.array(np.arange(100, 100 + n, dtype=np.int64), type=pa.int64()),
            pa.array([date(2020, 1, 1)] * n, type=pa.date32()),
            pa.array(outcome, type=pa.bool_()),
            pa.array([int(rng.integers(10, 350)) if y else None for y in outcome], type=pa.int32()),
            pa.array([365] * n, type=pa.int32()),
            pa.array([True] * n, type=pa.bool_()),
            pa.array([365] * n, type=pa.int32()),
            pa.array(rng.integers(30, 80, size=n, dtype=np.int16), type=pa.int16()),
            sex_dict,
            pa.nulls(n, type=pa.string()),
            pa.nulls(n, type=pa.string()),
        ],
        schema=population_schema(),
    )
    attrition = Attrition._create(
        (
            AttritionStep(
                step="target_cohort",
                description="Synthetic cohort",
                entries=n,
                persons=n,
                outcomes=int(outcome.sum()),
                removed_entries=0,
                removed_persons=0,
            ),
        )
    )
    return pg.PredictionData._create(
        problem=problem(),
        covariates=Covariates([Demographics()]),
        population=pop,
        attrition=attrition,
        covariate_data=cov_data,
        source=None,
        provenance=capture_provenance(spec_hash="synthetic_gbdt_hash", source=None, seed=seed),
    )


def test_normalize_legacy_estimator_payload_backfills_only_absent_keys() -> None:
    xgb_legacy = {
        "type": "XGBoost",
        "n_trees": 20,
        "max_depth": 4,
        "learning_rate": 0.05,
        "min_child_weight": 2.0,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "early_stopping_rounds": 10,
    }
    xgb_copy = dict(xgb_legacy)
    normalized = _normalize_legacy_estimator_payload(xgb_legacy)
    assert xgb_legacy == xgb_copy
    decoded = _codec.decode(normalized, Estimator)
    assert isinstance(decoded, XGBoost)
    assert decoded.search_space() == {}
    assert decoded.max_depth == 4
    assert decoded.learning_rate == 0.05
    assert decoded.min_child_weight == 2.0
    assert decoded.reg_lambda == 1.0
    assert decoded.colsample_bynode == 1.0
    assert decoded.max_bin == 256
    assert decoded.bagging_folds == 1
    assert decoded.calibrate == "none"

    # Minimal legacy payloads without optional search-default keys also decode concretely.
    for raw, expected_cls in (
        ({"type": "XGBoost", "n_trees": 10}, XGBoost),
        ({"type": "LightGBM", "n_trees": 10}, LightGBM),
        ({"type": "SurvivalXGBoost", "n_trees": 10}, SurvivalXGBoost),
        ({"type": "SurvivalLightGBM", "n_trees": 10}, SurvivalLightGBM),
    ):
        dec = _codec.decode(_normalize_legacy_estimator_payload(raw), Estimator)
        assert isinstance(dec, expected_cls)
        assert dec.search_space() == {}

    # Explicitly present Tier-2 keys are never modified.
    tier2_xgb = _codec.encode(
        XGBoost(
            n_trees=20,
            max_depth=4,
            learning_rate=0.05,
            min_child_weight="auto",
            reg_lambda=5.0,
            colsample_bynode=0.2,
            max_bin=64,
            bagging_folds=5,
            calibrate="platt",
        )
    )
    assert _normalize_legacy_estimator_payload(tier2_xgb) == tier2_xgb


def test_model_load_backfills_legacy_pre_tier2_xgboost_models(tmp_path: Path) -> None:
    pytest.importorskip("xgboost")
    data = _synthetic_gbdt_data(seed=17)
    part = pg.split(data, pg.Split(test_fraction=0.25, folds=2), seed=0)

    # 1. Binary XGBoost legacy payload (strip Tier-2 keys).
    bin_est = XGBoost(
        n_trees=5,
        max_depth=3,
        learning_rate=0.1,
        min_child_weight=1.0,
        reg_lambda=1.0,
        colsample_bynode=1.0,
        max_bin=256,
        bagging_folds=1,
        calibrate="none",
    )
    bin_model = pg.fit(bin_est, data, part, seed=0)
    bin_ref = pg.predict(bin_model, data, rows=part.test).risk
    bin_dir = tmp_path / "legacy_xgb"
    bin_model.save(bin_dir)
    header = json.loads((bin_dir / "model.json").read_text(encoding="utf-8"))
    for key in ("reg_lambda", "colsample_bynode", "max_bin", "bagging_folds", "calibrate"):
        header["estimator"].pop(key, None)
    (bin_dir / "model.json").write_text(json.dumps(header, indent=2), encoding="utf-8")

    loaded_bin = pg.Model.load(bin_dir)
    assert isinstance(loaded_bin.estimator, XGBoost)
    assert loaded_bin.estimator.search_space() == {}
    assert loaded_bin.estimator.reg_lambda == 1.0
    assert loaded_bin.estimator.colsample_bynode == 1.0
    assert loaded_bin.estimator.max_bin == 256
    assert loaded_bin.estimator.bagging_folds == 1
    assert loaded_bin.estimator.calibrate == "none"
    np.testing.assert_allclose(
        pg.predict(loaded_bin, data, rows=part.test).risk, bin_ref, atol=1e-12, rtol=1e-12
    )

    # 2. SurvivalXGBoost legacy payload (strip Tier-2 keys and method -> defaults to "discrete").
    surv_est = SurvivalXGBoost(
        method="discrete",
        n_intervals=3,
        n_trees=5,
        max_depth=3,
        learning_rate=0.1,
        min_child_weight=1.0,
        reg_lambda=1.0,
        colsample_bynode=1.0,
        max_bin=256,
    )
    surv_model = pg.fit(surv_est, data, part, horizons=[180, 365], seed=0)
    surv_ref = pg.predict(surv_model, data, rows=part.test).risk
    surv_dir = tmp_path / "legacy_surv_xgb"
    surv_model.save(surv_dir)
    s_header = json.loads((surv_dir / "model.json").read_text(encoding="utf-8"))
    for key in ("method", "reg_lambda", "colsample_bynode", "max_bin"):
        s_header["estimator"].pop(key, None)
    (surv_dir / "model.json").write_text(json.dumps(s_header, indent=2), encoding="utf-8")

    loaded_surv = pg.Model.load(surv_dir)
    assert isinstance(loaded_surv.estimator, SurvivalXGBoost)
    assert loaded_surv.estimator.search_space() == {}
    assert loaded_surv.estimator.method == "discrete"
    assert loaded_surv.estimator.reg_lambda == 1.0
    assert loaded_surv.estimator.colsample_bynode == 1.0
    assert loaded_surv.estimator.max_bin == 256
    np.testing.assert_allclose(
        pg.predict(loaded_surv, data, rows=part.test).risk, surv_ref, atol=1e-12, rtol=1e-12
    )

    # 3. Current Tier-2 XGBoost model retains its Tier-2 keys untouched on load.
    t2_est = XGBoost(
        n_trees=5,
        max_depth=4,
        learning_rate=0.05,
        min_child_weight="auto",
        reg_lambda=5.0,
        colsample_bynode=0.2,
        max_bin=64,
        bagging_folds=2,
        calibrate="platt",
    )
    t2_model = pg.fit(t2_est, data, part, seed=0)
    t2_dir = tmp_path / "tier2_xgb"
    t2_model.save(t2_dir)
    loaded_t2 = pg.Model.load(t2_dir)
    assert isinstance(loaded_t2.estimator, XGBoost)
    assert loaded_t2.estimator.search_space() == {}
    assert loaded_t2.estimator.reg_lambda == 5.0
    assert loaded_t2.estimator.colsample_bynode == 0.2
    assert loaded_t2.estimator.max_bin == 64
    assert loaded_t2.estimator.bagging_folds == 2
    assert loaded_t2.estimator.calibrate == "platt"
    assert loaded_t2.estimator.min_child_weight == "auto"


def test_model_load_backfills_legacy_pre_tier2_lightgbm_models(tmp_path: Path) -> None:
    pytest.importorskip("lightgbm")
    data = _synthetic_gbdt_data(seed=19)
    part = pg.split(data, pg.Split(test_fraction=0.25, folds=2), seed=0)

    # 1. Binary LightGBM legacy payload (strip Tier-2 keys).
    bin_est = LightGBM(
        n_trees=5,
        num_leaves=7,
        learning_rate=0.1,
        min_child_samples=5,
        min_child_weight=1.0,
        reg_lambda=1.0,
        max_bin=255,
        bagging_folds=1,
        calibrate="none",
    )
    bin_model = pg.fit(bin_est, data, part, seed=0)
    bin_ref = pg.predict(bin_model, data, rows=part.test).risk
    bin_dir = tmp_path / "legacy_lgb"
    bin_model.save(bin_dir)
    header = json.loads((bin_dir / "model.json").read_text(encoding="utf-8"))
    for key in ("reg_lambda", "min_child_weight", "max_bin", "bagging_folds", "calibrate"):
        header["estimator"].pop(key, None)
    (bin_dir / "model.json").write_text(json.dumps(header, indent=2), encoding="utf-8")

    loaded_bin = pg.Model.load(bin_dir)
    assert isinstance(loaded_bin.estimator, LightGBM)
    assert loaded_bin.estimator.search_space() == {}
    assert loaded_bin.estimator.reg_lambda == 1.0
    assert loaded_bin.estimator.min_child_weight == 1.0
    assert loaded_bin.estimator.max_bin == 255
    assert loaded_bin.estimator.bagging_folds == 1
    assert loaded_bin.estimator.calibrate == "none"
    np.testing.assert_allclose(
        pg.predict(loaded_bin, data, rows=part.test).risk, bin_ref, atol=1e-12, rtol=1e-12
    )

    # 2. SurvivalLightGBM legacy payload (strip Tier-2 keys and method -> defaults to "discrete").
    surv_est = SurvivalLightGBM(
        method="discrete",
        n_intervals=3,
        n_trees=5,
        num_leaves=7,
        learning_rate=0.1,
        min_child_samples=5,
        min_child_weight=1.0,
        reg_lambda=1.0,
        max_bin=255,
    )
    surv_model = pg.fit(surv_est, data, part, horizons=[180, 365], seed=0)
    surv_ref = pg.predict(surv_model, data, rows=part.test).risk
    surv_dir = tmp_path / "legacy_surv_lgb"
    surv_model.save(surv_dir)
    s_header = json.loads((surv_dir / "model.json").read_text(encoding="utf-8"))
    for key in ("method", "reg_lambda", "max_bin"):
        s_header["estimator"].pop(key, None)
    (surv_dir / "model.json").write_text(json.dumps(s_header, indent=2), encoding="utf-8")

    loaded_surv = pg.Model.load(surv_dir)
    assert isinstance(loaded_surv.estimator, SurvivalLightGBM)
    assert loaded_surv.estimator.search_space() == {}
    assert loaded_surv.estimator.method == "discrete"
    assert loaded_surv.estimator.reg_lambda == 1.0
    assert loaded_surv.estimator.max_bin == 255
    np.testing.assert_allclose(
        pg.predict(loaded_surv, data, rows=part.test).risk, surv_ref, atol=1e-12, rtol=1e-12
    )

    # 3. Current Tier-2 LightGBM model retains its Tier-2 keys untouched on load.
    t2_est = LightGBM(
        n_trees=5,
        num_leaves=7,
        learning_rate=0.05,
        min_child_samples=5,
        min_child_weight="auto",
        reg_lambda=5.0,
        max_bin=63,
        bagging_folds=2,
        calibrate="platt",
    )
    t2_model = pg.fit(t2_est, data, part, seed=0)
    t2_dir = tmp_path / "tier2_lgb"
    t2_model.save(t2_dir)
    loaded_t2 = pg.Model.load(t2_dir)
    assert isinstance(loaded_t2.estimator, LightGBM)
    assert loaded_t2.estimator.search_space() == {}
    assert loaded_t2.estimator.reg_lambda == 5.0
    assert loaded_t2.estimator.max_bin == 63
    assert loaded_t2.estimator.bagging_folds == 2
    assert loaded_t2.estimator.calibrate == "platt"
    assert loaded_t2.estimator.min_child_weight == "auto"
