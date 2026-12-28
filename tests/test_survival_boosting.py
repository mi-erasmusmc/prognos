"""Tests for SurvivalXGBoost and SurvivalLightGBM, subsampling, and survival tuning."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest
from scipy.sparse import csr_array

import prognos as pg
from prognos._backends import survival_boosting as sb_mod
from prognos._codec import from_json, to_json
from prognos._data import PredictionData
from prognos._db.covariates import reference_schema
from prognos._errors import DataError, SpecError
from prognos.extend import Features, TrainingData

SITE = pg.DataSource(
    name="synthetic",
    cdm_source_name="Synthetic",
    cdm_version="v5.4",
    vocabulary_version=None,
    source_release_date=None,
    dialect="duckdb",
)

SURV_PROBLEM = pg.Problem(
    target=pg.Cohort(1),
    outcome=pg.Cohort(3),
    time_at_risk=pg.TimeAtRisk(1, 365),
    incomplete_follow_up="keep",
)


def _synthetic_survival_data(
    *,
    n: int = 500,
    seed: int = 11,
    max_follow_up: int = 365,
    with_labs: bool = True,
    non_ph: bool = False,
) -> PredictionData:
    """Generate synthetic right-censored survival data with sparse + lab covariates."""
    rng = np.random.default_rng(seed)
    x_bin = (rng.random(n) < 0.45).astype(np.float64)
    x_cnt = rng.poisson(1.5, size=n).astype(np.float64)
    x_lab = np.where(rng.random(n) < 0.7, rng.normal(0.0, 1.0, size=n), np.nan)
    x_lab_eff = np.where(np.isnan(x_lab), 0.8, x_lab)

    if non_ph:
        # Non-proportional hazards: x_bin drives early risk (< 120d), x_lab drives late risk.
        t_early = np.ceil(rng.exponential(scale=np.where(x_bin > 0, 120.0, 900.0))).astype(np.int64)
        t_late = 120 + np.ceil(
            rng.exponential(scale=400.0 * np.exp(-0.8 * x_lab_eff - 0.15 * x_cnt))
        ).astype(np.int64)
        event_time = np.minimum(t_early, t_late)
    else:
        eta = 1.1 * x_bin + 0.25 * np.log1p(x_cnt) + 0.7 * x_lab_eff
        scale = 450.0 * np.exp(-eta / 1.4)
        event_time = np.ceil(scale * rng.weibull(1.4, size=n)).astype(np.int64)

    # Realistic administrative censoring: 60% observed to max_follow_up, 40% censored earlier.
    censor_time = np.where(
        rng.random(n) < 0.6,
        max_follow_up,
        rng.integers(30, max_follow_up + 1, size=n, dtype=np.int64),
    )
    days = np.minimum(event_time, censor_time).clip(1, max_follow_up)
    outcome = event_time <= censor_time

    rows: list[dict[str, Any]] = []
    for i in range(n):
        if x_bin[i] > 0:
            rows.append({"row_id": i, "covariate_id": 101, "value": 1.0, "day_offset": None})
        if x_cnt[i] > 0:
            rows.append(
                {"row_id": i, "covariate_id": 102, "value": float(x_cnt[i]), "day_offset": None}
            )
        if with_labs and not np.isnan(x_lab[i]):
            rows.append(
                {"row_id": i, "covariate_id": 103, "value": float(x_lab[i]), "day_offset": None}
            )

    cov_schema = pa.schema(
        [
            pa.field("row_id", pa.int32()),
            pa.field("covariate_id", pa.int64()),
            pa.field("value", pa.float32()),
            pa.field("day_offset", pa.int32()),
        ]
    )
    ref_rows = [
        {
            "covariate_id": 101,
            "name": "risk condition",
            "analysis": "Concepts",
            "concept_id": 101,
            "unit_concept_id": None,
            "value_concept_id": None,
            "window_start": -365,
            "window_end": -1,
            "is_binary": True,
            "missing_means_zero": True,
        },
        {
            "covariate_id": 102,
            "name": "visit count",
            "analysis": "Concepts(condition, value='count', -365..-1)",
            "concept_id": 102,
            "unit_concept_id": None,
            "value_concept_id": None,
            "window_start": -365,
            "window_end": -1,
            "is_binary": False,
            "missing_means_zero": True,
        },
    ]
    if with_labs:
        ref_rows.append(
            {
                "covariate_id": 103,
                "name": "biomarker",
                "analysis": "MeasurementValues",
                "concept_id": 103,
                "unit_concept_id": None,
                "value_concept_id": None,
                "window_start": -365,
                "window_end": -1,
                "is_binary": False,
                "missing_means_zero": False,
            }
        )
    pop = pa.table(
        {
            "row_id": pa.array(range(n), pa.int32()),
            "person_id": pa.array(range(n), pa.int64()),
            "index_date": pa.array(np.zeros(n, dtype=np.int32)).cast(pa.date32()),
            "outcome": pa.array(outcome, pa.bool_()),
            "days_to_outcome": pa.array(
                [
                    int(d) if y else None
                    for d, y in zip(days.tolist(), outcome.tolist(), strict=True)
                ],
                type=pa.int32(),
            ),
            "days_at_risk": pa.array(days, pa.int32()),
            "follow_up_complete": pa.array(days >= max_follow_up, type=pa.bool_()),
            "days_of_prior_observation": pa.array(np.full(n, 400, dtype=np.int32)),
            "age": pa.array(np.full(n, 50, dtype=np.int16())),
            "sex": pa.array(["female"] * n),
            "race": pa.array(["unknown"] * n),
            "ethnicity": pa.array(["unknown"] * n),
        }
    )
    return PredictionData.from_arrow(
        SURV_PROBLEM,
        population=pop,
        covariates=pa.Table.from_pylist(rows, schema=cov_schema),
        covariate_reference=pa.Table.from_pylist(ref_rows, schema=reference_schema()),
        source=SITE,
    )


def test_survival_boosting_specs_and_codec() -> None:
    """SurvivalXGBoost and SurvivalLightGBM validate parameters and round-trip JSON."""
    xgb_s = pg.SurvivalXGBoost(method="poisson", n_intervals=8, binning="uniform", n_trees=50)
    lgb_s = pg.SurvivalLightGBM(
        method="discrete",
        n_intervals=6,
        binning="quantile",
        max_person_periods=None,
        num_leaves=pg.Choice((15, 31)),
    )
    assert (
        from_json(to_json(xgb_s, kind="estimator"), pg.SurvivalXGBoost, kind="estimator") == xgb_s
    )
    assert (
        from_json(to_json(lgb_s, kind="estimator"), pg.SurvivalLightGBM, kind="estimator") == lgb_s
    )
    assert xgb_s.with_rounds(20).n_trees == 20
    assert lgb_s.with_rounds(25).n_trees == 25
    assert pg.SurvivalXGBoost.outcome_type == "survival"
    assert pg.SurvivalLightGBM.outcome_type == "survival"

    with pytest.raises(SpecError):
        pg.SurvivalXGBoost(method="invalid")  # type: ignore[arg-type]
    with pytest.raises(SpecError):
        pg.SurvivalLightGBM(method="invalid")  # type: ignore[arg-type]
    with pytest.raises(SpecError):
        pg.SurvivalXGBoost(n_basis=0)
    with pytest.raises(SpecError):
        pg.SurvivalXGBoost(n_intervals=0)
    with pytest.raises(SpecError):
        pg.SurvivalLightGBM(binning="log")  # type: ignore[arg-type]
    with pytest.raises(SpecError):
        pg.SurvivalXGBoost(max_person_periods=0)
    with pytest.raises(SpecError):
        pg.SurvivalLightGBM(max_person_periods=True)  # type: ignore[arg-type]


@pytest.mark.boosting
@pytest.mark.lightgbm
@pytest.mark.parametrize(
    ("estimator", "method_label"),
    [
        (
            pg.SurvivalXGBoost(
                method="discrete", n_intervals=6, n_trees=35, max_depth=3, learning_rate=0.1
            ),
            "xgb_discrete",
        ),
        (
            pg.SurvivalXGBoost(
                method="poisson", n_intervals=6, n_trees=35, max_depth=3, learning_rate=0.1
            ),
            "xgb_poisson",
        ),
        (pg.SurvivalXGBoost(method="cox", n_trees=35, max_depth=3, learning_rate=0.1), "xgb_cox"),
        (
            pg.SurvivalLightGBM(
                method="discrete", n_intervals=6, n_trees=35, num_leaves=15, learning_rate=0.1
            ),
            "lgb_discrete",
        ),
        (
            pg.SurvivalLightGBM(
                method="poisson", n_intervals=6, n_trees=35, num_leaves=15, learning_rate=0.1
            ),
            "lgb_poisson",
        ),
    ],
)
def test_survival_boosting_all_methods_monotonic_discriminative_and_save_load(
    estimator: pg.extend.Estimator, method_label: str, tmp_path: Path
) -> None:
    """All 5 survival GBDT methods produce monotone [0, 1] risks, good C-index & exact save."""
    data = _synthetic_survival_data(
        n=600, seed=13, max_follow_up=365, non_ph=(method_label.endswith("discrete"))
    )
    res = pg.develop(
        SURV_PROBLEM,
        data,
        estimator=estimator,
        horizons=[90, 180, 365],
        split=pg.Split(test_fraction=0.25, folds=2),
        seed=7,
    )
    c_idx = res.evaluation["test"].metric("c_index").value
    assert c_idx is not None and np.isfinite(c_idx) and c_idx > 0.65, (
        f"{method_label} c_index={c_idx}"
    )

    # Check predictions across horizons and grid are in [0, 1] and non-decreasing in horizon.
    preds = pg.predict(res.model, data, horizons=[30, 90, 180, 300, 365], label="train")
    tbl = preds.to_arrow()
    r_mat = np.column_stack([tbl.column(f"risk_{h}").to_numpy() for h in (30, 90, 180, 300, 365)])
    assert np.all(np.isfinite(r_mat))
    assert np.all((r_mat >= 0.0) & (r_mat <= 1.0))
    assert np.all(np.diff(r_mat, axis=1) >= -1e-12)

    # Synthetic time columns must NEVER appear in importance()!
    imp = res.model.fitted_estimator.importance()
    assert set(imp).issubset({101, 102, 103})

    # Exact save/load round-trip
    save_dir = tmp_path / method_label
    res.model.save(save_dir)
    loaded = pg.Model.load(save_dir)
    preds_loaded = pg.predict(loaded, data, horizons=[30, 90, 180, 300, 365], label="train")
    tbl_loaded = preds_loaded.to_arrow()
    r_loaded = np.column_stack(
        [tbl_loaded.column(f"risk_{h}").to_numpy() for h in (30, 90, 180, 300, 365)]
    )
    assert np.max(np.abs(r_mat - r_loaded)) == 0.0
    assert loaded.fitted_estimator.importance() == pytest.approx(imp, rel=1e-12)

    # Horizon beyond max_day raises DataError on predict AND ModelValidation
    max_day = int(getattr(res.model.fitted_estimator, "max_day", 365))
    with pytest.raises(DataError):
        pg.predict(res.model, data, horizons=[max_day + 50], label="train")
    with pytest.raises((DataError, SpecError)):
        pg.ModelValidation(model=res.model, horizons=[max_day + 50])


@pytest.mark.boosting
@pytest.mark.lightgbm
@pytest.mark.parametrize(
    "estimator",
    [
        pg.SurvivalXGBoost(
            method="discrete",
            n_intervals=4,
            n_trees=5,
            max_depth=2,
            learning_rate=0.1,
            reg_lambda=1.0,
        ),
        pg.SurvivalXGBoost(
            method="poisson",
            n_intervals=4,
            n_trees=5,
            max_depth=2,
            learning_rate=0.1,
            reg_lambda=1.0,
        ),
        pg.SurvivalXGBoost(method="cox", n_trees=5, max_depth=2, learning_rate=0.1, reg_lambda=1.0),
        pg.SurvivalLightGBM(
            method="discrete",
            n_intervals=4,
            n_trees=5,
            num_leaves=7,
            learning_rate=0.1,
            reg_lambda=1.0,
        ),
        pg.SurvivalLightGBM(
            method="poisson",
            n_intervals=4,
            n_trees=5,
            num_leaves=7,
            learning_rate=0.1,
            reg_lambda=1.0,
        ),
        pg.SurvivalLightGBM(
            method="cox", n_trees=5, num_leaves=7, learning_rate=0.1, reg_lambda=1.0
        ),
    ],
)
def test_zero_covariate_survival_boosting_fallback_saves_and_loads(
    estimator: pg.extend.Estimator, tmp_path: Path
) -> None:
    """Zero-covariate survival boosting falls back to constant hazards and round-trips cleanly."""
    n = 60
    rng = np.random.default_rng(5)
    days = rng.integers(10, 200, size=n, dtype=np.int64)
    outcome = rng.random(n) < 0.3
    empty_ref = pa.Table.from_pylist([], schema=reference_schema())
    empty_feats = Features.from_csr(
        csr_array((n, 0), dtype=np.float32), empty_ref, row_ids=np.arange(n, dtype=np.int64)
    )
    td = TrainingData(
        features=empty_feats,
        outcome=outcome,
        days_at_risk=days,
        validation=None,
        seed=1,
        threads=1,
    )
    fitted = estimator.fit(td)
    r1 = fitted.predict_risk(empty_feats, horizons=[30, 100])
    assert r1.shape == (n, 2)
    assert np.all((r1 >= 0.0) & (r1 <= 1.0))
    assert np.all(r1[:, 1] >= r1[:, 0] - 1e-12)

    save_dir = tmp_path / f"{type(estimator).__name__}_{getattr(estimator, 'method', 'x')}"
    save_dir.mkdir()
    fitted.save(save_dir)
    loaded = estimator.load_fitted(save_dir)
    r2 = loaded.predict_risk(empty_feats, horizons=[30, 100])
    assert np.array_equal(r1, r2)


@pytest.mark.boosting
@pytest.mark.lightgbm
def test_exact_subsampling_calibration_parity_discrete_and_poisson() -> None:
    """Non-event subsampling keeps unbiased event risks (no base_score double-counting)."""
    rng = np.random.default_rng(99)
    n = 2500
    # Pure constant-hazard exponential survival (rate = 0.002/day) over 100 days.
    # True 100-day cumulative risk = 1 - exp(-0.2) ~= 0.18127.
    true_rate = 0.002
    event_time = np.ceil(rng.exponential(1.0 / true_rate, size=n)).astype(np.int64)
    days = np.minimum(event_time, 100)
    outcome = event_time <= 100
    emp_risk_100 = float(np.mean(outcome))

    # One uninformative noise feature so trees fit without constant-hazard shortcut.
    x = rng.normal(size=(n, 1)).astype(np.float32)
    ref = pa.Table.from_pylist(
        [
            {
                "covariate_id": 1,
                "name": "noise",
                "analysis": "MeasurementValues",
                "concept_id": 1,
                "unit_concept_id": None,
                "value_concept_id": None,
                "window_start": -30,
                "window_end": -1,
                "is_binary": False,
                "missing_means_zero": False,
            }
        ],
        schema=reference_schema(),
    )
    feats = Features.from_csr(csr_array(x), ref, row_ids=np.arange(n, dtype=np.int64))
    td = TrainingData(
        features=feats, outcome=outcome, days_at_risk=days, validation=None, seed=3, threads=2
    )

    # Full expansion has ~2500 * 10 = ~22,500 person-period rows.
    # Cap at 3,000 -> q ~= 0.11 (almost 10x subsampling!).
    for est in (
        pg.SurvivalXGBoost(
            method="discrete",
            n_intervals=10,
            max_person_periods=3_000,
            n_trees=15,
            max_depth=2,
            learning_rate=0.05,
            reg_lambda=1.0,
        ),
        pg.SurvivalXGBoost(
            method="poisson",
            n_intervals=10,
            max_person_periods=3_000,
            n_trees=15,
            max_depth=2,
            learning_rate=0.05,
            reg_lambda=1.0,
        ),
        pg.SurvivalLightGBM(
            method="discrete",
            n_intervals=10,
            max_person_periods=3_000,
            n_trees=15,
            num_leaves=4,
            learning_rate=0.05,
            reg_lambda=1.0,
        ),
        pg.SurvivalLightGBM(
            method="poisson",
            n_intervals=10,
            max_person_periods=3_000,
            n_trees=15,
            num_leaves=4,
            learning_rate=0.05,
            reg_lambda=1.0,
        ),
    ):
        fitted = est.fit(td)
        mean_pred = float(np.mean(fitted.predict_risk(feats, horizons=[100])[:, 0]))
        assert abs(mean_pred - emp_risk_100) < 0.025, (
            f"{est} subsampled mean risk {mean_pred:.4f} far from empirical {emp_risk_100:.4f}"
        )


@pytest.mark.lightgbm
def test_survival_lightgbm_streamed_csr_matches_monolithic_with_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Streamed CSR path aligns validation bin mappers even with sparse/constant/all-NaN cols."""
    data = _synthetic_survival_data(n=240, seed=21, max_follow_up=365, with_labs=True)
    spec = pg.SurvivalLightGBM(
        method="discrete", n_intervals=5, n_trees=20, num_leaves=15, learning_rate=0.1
    )
    sp = pg.Split(test_fraction=0.25, folds=2)
    res_mono = pg.develop(SURV_PROBLEM, data, estimator=spec, horizons=[180, 365], split=sp, seed=4)
    p_mono = (
        pg.predict(res_mono.model, data, horizons=[180, 365], label="train")
        .to_arrow()
        .column("risk_365")
        .to_numpy()
    )

    orig_stream = sb_mod._build_streamed_lgb_dataset
    stream_calls = 0

    def _counting_stream(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        nonlocal stream_calls
        stream_calls += 1
        return orig_stream(*args, **kwargs)

    monkeypatch.setattr(sb_mod, "_PP_STREAM_ROWS", 100)
    monkeypatch.setattr(sb_mod, "_SPARSE_CELL_THRESHOLD", 0)
    monkeypatch.setattr(sb_mod, "_build_streamed_lgb_dataset", _counting_stream)
    res_stream = pg.develop(
        SURV_PROBLEM, data, estimator=spec, horizons=[180, 365], split=sp, seed=4
    )
    assert stream_calls > 0
    p_stream = (
        pg.predict(res_stream.model, data, horizons=[180, 365], label="train")
        .to_arrow()
        .column("risk_365")
        .to_numpy()
    )
    save_dir = tmp_path / "slgb_streamed"
    res_stream.model.save(save_dir)
    loaded = pg.Model.load(save_dir)
    p_loaded = (
        pg.predict(loaded, data, horizons=[180, 365], label="train")
        .to_arrow()
        .column("risk_365")
        .to_numpy()
    )
    monkeypatch.undo()

    assert np.max(np.abs(p_mono - p_stream)) < 1e-12
    assert np.max(np.abs(p_stream - p_loaded)) == 0.0
    assert res_mono.model.fitted_estimator.importance() == pytest.approx(
        loaded.fitted_estimator.importance(), rel=1e-12
    )


@pytest.mark.lightgbm
@pytest.mark.parametrize("method", ["discrete", "poisson"])
def test_survival_lightgbm_streamed_validation_with_constant_and_empty_cols(
    method: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: streamed train+val with constant/zero/all-NaN cols + sparse=True never fails."""
    rng = np.random.default_rng(77)
    n_tr, n_va = 600, 150
    n_sp, n_lab = 20, 15
    # Include constant-1.0 sparse col, all-zero sparse col, sparse counts, labs & all-NaN lab.
    x_tr = np.zeros((n_tr, n_sp + n_lab), dtype=np.float64)
    x_va = np.zeros((n_va, n_sp + n_lab), dtype=np.float64)
    x_tr[:, 0] = (
        1.0  # constant 1.0 (previously triggered num_groups mismatch in add_features_from!)
    )
    x_va[:, 0] = 1.0
    # col 1 stays all 0.0
    x_tr[:, 2:n_sp] = (rng.random((n_tr, n_sp - 2)) < 0.08).astype(np.float64) * rng.integers(
        1, 5, size=(n_tr, n_sp - 2)
    )
    x_va[:, 2:n_sp] = (rng.random((n_va, n_sp - 2)) < 0.08).astype(np.float64) * rng.integers(
        1, 5, size=(n_va, n_sp - 2)
    )
    # Labs: col n_sp stays all-missing (absent), rest 15% observed
    lab_tr = np.where(rng.random((n_tr, n_lab - 1)) < 0.15, rng.normal(size=(n_tr, n_lab - 1)), 0.0)
    lab_va = np.where(rng.random((n_va, n_lab - 1)) < 0.15, rng.normal(size=(n_va, n_lab - 1)), 0.0)
    x_tr[:, n_sp + 1 :] = lab_tr
    x_va[:, n_sp + 1 :] = lab_va

    ref_rows = [
        {
            "covariate_id": 1000 + j,
            "name": f"f{j}",
            "analysis": "Concepts" if j < n_sp else "MeasurementValues",
            "concept_id": 1000 + j,
            "unit_concept_id": None,
            "value_concept_id": None,
            "window_start": -365,
            "window_end": -1,
            "is_binary": j == 0,
            "missing_means_zero": j < n_sp,
        }
        for j in range(n_sp + n_lab)
    ]
    ref = pa.Table.from_pylist(ref_rows, schema=reference_schema())
    f_tr = Features.from_csr(csr_array(x_tr), ref, row_ids=np.arange(n_tr, dtype=np.int64))
    f_va = Features.from_csr(csr_array(x_va), ref, row_ids=np.arange(n_va, dtype=np.int64))

    days_tr = rng.integers(10, 366, size=n_tr, dtype=np.int64)
    days_va = rng.integers(10, 366, size=n_va, dtype=np.int64)
    y_tr = rng.random(n_tr) < (0.05 + 0.15 * (x_tr[:, 2] > 0))
    y_va = rng.random(n_va) < (0.05 + 0.15 * (x_va[:, 2] > 0))

    td_va = TrainingData(
        features=f_va, outcome=y_va, days_at_risk=days_va, validation=None, seed=1, threads=2
    )
    td_tr = TrainingData(
        features=f_tr, outcome=y_tr, days_at_risk=days_tr, validation=td_va, seed=1, threads=2
    )

    # Uniform binning creates equal-width intervals -> constant log_width time column too!
    spec = pg.SurvivalLightGBM(
        method=method,  # type: ignore[arg-type]
        n_intervals=5,
        binning="uniform",
        n_trees=20,
        num_leaves=15,
        learning_rate=0.1,
        reg_lambda=1.0,
        early_stopping_rounds=5,
    )
    # Monolithic baseline (with sparse=True enabled)
    monkeypatch.setattr(sb_mod, "_SPARSE_CELL_THRESHOLD", 0)
    fit_mono = spec.fit(td_tr)
    r_mono = fit_mono.predict_risk(f_va, horizons=[90, 180, 365])

    # Streamed CSR path (with sparse=True enabled and tiny stream row threshold)
    orig_stream = sb_mod._build_streamed_lgb_dataset
    stream_calls = 0

    def _counting_stream(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        nonlocal stream_calls
        stream_calls += 1
        return orig_stream(*args, **kwargs)

    monkeypatch.setattr(sb_mod, "_PP_STREAM_ROWS", 100)
    monkeypatch.setattr(sb_mod, "_build_streamed_lgb_dataset", _counting_stream)
    fit_stream = spec.fit(td_tr)
    r_stream = fit_stream.predict_risk(f_va, horizons=[90, 180, 365])
    monkeypatch.undo()

    assert stream_calls > 0

    assert np.all(np.isfinite(r_stream))
    assert np.all((r_stream >= 0.0) & (r_stream <= 1.0))
    assert np.max(np.abs(r_mono - r_stream)) < 1e-12


@pytest.mark.boosting
@pytest.mark.lightgbm
def test_survival_eunomia_recalibrate_integrated_brier_and_study(tmp_path: Path) -> None:
    """Eunomia survival GBDT: develop, validate, recalibrate, integrated_brier, Study & report."""
    cdm = pg.eunomia()
    cov = pg.Covariates(
        analyses=[
            pg.covariates.Demographics(),
            pg.covariates.Concepts("condition", window=pg.covariates.Window(-365, -1)),
        ]
    )
    data = pg.extract(SURV_PROBLEM, cdm, covariates=cov)
    sp = pg.Split(test_fraction=0.25, folds=2)

    # 1. Tuning with metric='integrated_brier' + HTML report
    res_xgb = pg.develop(
        SURV_PROBLEM,
        data,
        estimator=pg.SurvivalXGBoost(
            method="discrete",
            n_intervals=5,
            n_trees=20,
            max_depth=pg.Choice((2, 4)),
            learning_rate=0.1,
            reg_lambda=1.0,
        ),
        tuning=pg.Tuning(metric="integrated_brier"),
        split=sp,
        seed=1,
    )
    assert res_xgb.model.tuning is not None
    assert res_xgb.model.tuning.num_rows == 2
    ib = res_xgb.evaluation["test"].metric("integrated_brier").value
    assert ib is not None and np.isfinite(ib)
    report_path = res_xgb.report(tmp_path / "sxgb_report.html")
    html = report_path.read_text(encoding="utf-8")
    assert "gradient-boosted decision trees" in html
    assert "integrated Brier score" in html

    # 2. Validate & recalibrate (intercept & slope) on non-Cox SurvivalXGBoost
    val_res = pg.validate(res_xgb.model, data, seed=1)
    vc = val_res.evaluation.metric("c_index").value
    assert vc is not None and np.isfinite(vc)
    recal_int = pg.recalibrate(val_res, method="intercept")
    recal_slp = pg.recalibrate(val_res, method="slope")
    assert recal_int.model.outcome_type == "survival"
    assert recal_slp.model.outcome_type == "survival"

    # 3. PreparedSplit parity with SurvivalLightGBM + Choice search (including streamed OOF path)
    import prognos._prepared as prepared_mod

    partition = pg.split(data, sp, seed=1)
    with pg.prepare(
        data, partition, preprocessing=pg.SurvivalLightGBM().default_preprocessing(), seed=1
    ) as prep:
        slgb_search = pg.SurvivalLightGBM(
            method="discrete",
            n_intervals=5,
            n_trees=20,
            num_leaves=pg.Choice((7, 15)),
            learning_rate=0.1,
            reg_lambda=1.0,
        )
        m_prep = pg.fit(
            slgb_search,
            prep,
            tuning=pg.Tuning(metric="integrated_brier"),
            seed=1,
        )
        assert m_prep.outcome_type == "survival"
        assert m_prep.tuning is not None and m_prep.tuning.num_rows == 2

        orig_cap = prepared_mod._PREPARED_OOF_STREAM_CELLS
        prepared_mod._PREPARED_OOF_STREAM_CELLS = 100
        try:
            m_prep_stream = pg.fit(
                slgb_search,
                prep,
                tuning=pg.Tuning(metric="integrated_brier"),
                seed=1,
            )
        finally:
            prepared_mod._PREPARED_OOF_STREAM_CELLS = orig_cap
        assert m_prep_stream.tuning is not None
        assert m_prep.tuning.to_pylist() == m_prep_stream.tuning.to_pylist()

    # 4. Multi-model Study comparing survival estimators (CoxRegression when Cyclops is available)
    study_analyses: list[pg.Analysis] = [
        pg.Analysis(
            name="sxgb",
            problem=SURV_PROBLEM,
            covariates=cov,
            estimator=pg.SurvivalXGBoost(
                method="discrete", n_intervals=5, n_trees=15, max_depth=3, learning_rate=0.1
            ),
            split=sp,
        ),
        pg.Analysis(
            name="slgb",
            problem=SURV_PROBLEM,
            covariates=cov,
            estimator=pg.SurvivalLightGBM(
                method="poisson", n_intervals=5, n_trees=15, num_leaves=15, learning_rate=0.1
            ),
            split=sp,
        ),
    ]
    if importlib.util.find_spec("cyclops") is not None:
        study_analyses.insert(
            0,
            pg.Analysis(
                name="cox",
                problem=SURV_PROBLEM,
                covariates=cov,
                estimator=pg.CoxRegression(variance=0.1),
                split=sp,
            ),
        )
    study = pg.Study(name="survival_comparison", analyses=study_analyses)
    study_res = pg.run(study, cdm)
    assert len(study_res.developments) == len(study_analyses)
    assert study_res.failures.num_rows == 0


def test_survival_xgboost_fold_cache_reuses_matrices(monkeypatch: pytest.MonkeyPatch) -> None:
    """SurvivalXGBoost reuses QuantileDMatrix across candidates inside boosting_fold_cache."""
    from prognos._backends.boosting import boosting_fold_cache

    pdata = _synthetic_survival_data(n=240, seed=7)
    pop = pdata.population
    days = pop.column("days_at_risk").to_numpy(zero_copy_only=False).astype(np.int64)
    out = pop.column("outcome").to_numpy(zero_copy_only=False).astype(np.bool_)
    mat = pdata.covariate_data.to_csr()
    ref = pdata.covariate_data.reference
    tr_f = Features.from_csr(mat[:200], ref)
    va_f = Features.from_csr(mat[200:], ref)
    val_data = TrainingData(
        features=va_f,
        outcome=out[200:],
        days_at_risk=days[200:],
        validation=None,
        seed=13,
        threads=1,
    )
    training = TrainingData(
        features=tr_f,
        outcome=out[:200],
        days_at_risk=days[:200],
        validation=val_data,
        seed=13,
        threads=1,
    )

    # 1. Discrete SurvPE caches both train and val QuantileDMatrix across grid candidates
    orig_pp = sb_mod._build_pp_xgboost_matrix
    pp_calls = 0

    def _counting_pp(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        nonlocal pp_calls
        pp_calls += 1
        return orig_pp(*args, **kwargs)

    monkeypatch.setattr(sb_mod, "_build_pp_xgboost_matrix", _counting_pp)
    spec_a = pg.SurvivalXGBoost(
        method="discrete", n_intervals=5, n_trees=8, max_depth=3, learning_rate=0.1, reg_lambda=1.0
    )
    spec_b = pg.SurvivalXGBoost(
        method="discrete",
        n_intervals=5,
        n_trees=8,
        max_depth=5,
        learning_rate=0.05,
        reg_lambda=1.0,
    )
    with boosting_fold_cache():
        fit_a = sb_mod.fit_survival_xgboost(spec_a, training)
        fit_b = sb_mod.fit_survival_xgboost(spec_b, training)
    assert pp_calls == 2  # 1 train + 1 val build across 2 grid candidates
    uncached_b = sb_mod.fit_survival_xgboost(spec_b, training)
    np.testing.assert_allclose(
        fit_b.predict_risk(va_f, horizons=[180, 365]),
        uncached_b.predict_risk(va_f, horizons=[180, 365]),
        atol=1e-12,
    )
    assert fit_a.n_trees >= 1

    # 2. Cox method caches train/val matrices across grid candidates
    orig_cox = sb_mod._build_xgboost_matrices
    cox_calls = 0

    def _counting_cox(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        nonlocal cox_calls
        cox_calls += 1
        return orig_cox(*args, **kwargs)

    monkeypatch.setattr(sb_mod, "_build_xgboost_matrices", _counting_cox)
    cox_a = pg.SurvivalXGBoost(
        method="cox", n_trees=8, max_depth=3, learning_rate=0.1, reg_lambda=1.0
    )
    cox_b = pg.SurvivalXGBoost(
        method="cox", n_trees=8, max_depth=5, learning_rate=0.05, reg_lambda=1.0
    )
    with boosting_fold_cache():
        sb_mod.fit_survival_xgboost(cox_a, training)
        fit_cox_b = sb_mod.fit_survival_xgboost(cox_b, training)
    assert cox_calls == 1
    uncached_cox_b = sb_mod.fit_survival_xgboost(cox_b, training)
    np.testing.assert_allclose(
        fit_cox_b.predict_risk(va_f, horizons=[180, 365]),
        uncached_cox_b.predict_risk(va_f, horizons=[180, 365]),
        atol=1e-12,
    )


def test_survival_lightgbm_fold_cache_reuses_datasets(monkeypatch: pytest.MonkeyPatch) -> None:
    """SurvivalLightGBM reuses binned Datasets across candidates inside lightgbm_fold_cache."""
    from prognos._backends.lightgbm import lightgbm_fold_cache

    pdata = _synthetic_survival_data(n=240, seed=19)
    pop = pdata.population
    days = pop.column("days_at_risk").to_numpy(zero_copy_only=False).astype(np.int64)
    out = pop.column("outcome").to_numpy(zero_copy_only=False).astype(np.bool_)
    mat = pdata.covariate_data.to_csr()
    ref = pdata.covariate_data.reference
    tr_f = Features.from_csr(mat[:200], ref)
    va_f = Features.from_csr(mat[200:], ref)
    val_data = TrainingData(
        features=va_f,
        outcome=out[200:],
        days_at_risk=days[200:],
        validation=None,
        seed=23,
        threads=1,
    )
    training = TrainingData(
        features=tr_f,
        outcome=out[:200],
        days_at_risk=days[:200],
        validation=val_data,
        seed=23,
        threads=1,
    )

    orig_build = sb_mod._build_pp_lightgbm_dataset_pair
    calls = 0

    def _counting_build(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        nonlocal calls
        calls += 1
        return orig_build(*args, **kwargs)

    monkeypatch.setattr(sb_mod, "_build_pp_lightgbm_dataset_pair", _counting_build)
    spec_a = pg.SurvivalLightGBM(
        method="discrete",
        n_intervals=5,
        n_trees=8,
        num_leaves=15,
        learning_rate=0.1,
        reg_lambda=1.0,
    )
    spec_b = pg.SurvivalLightGBM(
        method="discrete",
        n_intervals=5,
        n_trees=8,
        num_leaves=31,
        learning_rate=0.05,
        reg_lambda=1.0,
    )
    with lightgbm_fold_cache():
        sb_mod.fit_survival_lightgbm(spec_a, training)
        fit_b = sb_mod.fit_survival_lightgbm(spec_b, training)
    assert calls == 1
    uncached_b = sb_mod.fit_survival_lightgbm(spec_b, training)
    np.testing.assert_allclose(
        fit_b.predict_risk(va_f, horizons=[180, 365]),
        uncached_b.predict_risk(va_f, horizons=[180, 365]),
        atol=1e-12,
    )


def test_xgboost_warns_once_when_omp_num_threads_throttles(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """XGBoost warns once when OMP_NUM_THREADS restricts OpenMP below training.threads."""
    import logging

    from prognos._backends import boosting as b_mod

    monkeypatch.setattr(b_mod, "_OMP_THROTTLE_WARNED", False)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    with caplog.at_level(logging.WARNING, logger="prognos"):
        b_mod._warn_if_omp_throttled(4)
        assert not caplog.records

        monkeypatch.setenv("OMP_NUM_THREADS", "1")
        b_mod._warn_if_omp_throttled(1)
        assert not caplog.records

        b_mod._warn_if_omp_throttled(8)
        b_mod._warn_if_omp_throttled(8)
        assert len(caplog.records) == 1
        assert "OMP_NUM_THREADS=1" in caplog.records[0].message


def test_survival_boosting_cache_memory_val_days_and_omp_thread_limit(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify lightweight float base_offset caching, val days validation, and OMP_THREAD_LIMIT."""
    import logging

    from prognos._backends import boosting as b_mod
    from prognos._backends.boosting import boosting_fold_cache

    pdata = _synthetic_survival_data(n=120, seed=31)
    pop = pdata.population
    days = pop.column("days_at_risk").to_numpy(zero_copy_only=False).astype(np.int64)
    out = pop.column("outcome").to_numpy(zero_copy_only=False).astype(np.bool_)
    mat = pdata.covariate_data.to_csr()
    ref = pdata.covariate_data.reference
    tr_f = Features.from_csr(mat[:90], ref)
    va_f = Features.from_csr(mat[90:], ref)

    # 1. Invalid validation days_at_risk <= 0 raises DataError (prevents sign flip in Cox XGBoost)
    bad_val_days = days[90:].copy()
    bad_val_days[0] = 0
    bad_td = TrainingData(
        features=tr_f,
        outcome=out[:90],
        days_at_risk=days[:90],
        validation=TrainingData(
            features=va_f,
            outcome=out[90:],
            days_at_risk=bad_val_days,
            validation=None,
            seed=1,
            threads=1,
            outcome_type="survival",
        ),
        seed=1,
        threads=1,
        outcome_type="survival",
    )
    with pytest.raises(DataError, match="days_at_risk"):
        sb_mod.fit_survival_xgboost(
            pg.SurvivalXGBoost(
                method="cox", n_trees=5, max_depth=3, learning_rate=0.1, reg_lambda=1.0
            ),
            bad_td,
        )
    with pytest.raises(DataError, match="days_at_risk"):
        sb_mod.fit_survival_lightgbm(
            pg.SurvivalLightGBM(
                method="discrete", n_trees=5, num_leaves=15, learning_rate=0.1, reg_lambda=1.0
            ),
            bad_td,
        )

    # 2. Fold cache stores float base_offset (never pins _PersonPeriodPlan arrays)
    entries: dict[Any, Any] = {}
    good_td = TrainingData(
        features=tr_f,
        outcome=out[:90],
        days_at_risk=days[:90],
        validation=TrainingData(
            features=va_f,
            outcome=out[90:],
            days_at_risk=days[90:],
            validation=None,
            seed=1,
            threads=1,
            outcome_type="survival",
        ),
        seed=1,
        threads=1,
        outcome_type="survival",
    )
    with boosting_fold_cache(entries=entries, max_entries=2):
        sb_mod.fit_survival_xgboost(
            pg.SurvivalXGBoost(
                method="discrete",
                n_intervals=4,
                n_trees=5,
                max_depth=3,
                learning_rate=0.1,
                reg_lambda=1.0,
            ),
            good_td,
        )
        assert len(entries) == 1
        cached_val = next(iter(entries.values()))
        assert isinstance(cached_val[1], float)  # base_offset float, not _PersonPeriodPlan

    # 3. OMP_THREAD_LIMIT warns independently for LightGBM (while OMP_NUM_THREADS does not)
    monkeypatch.setattr(b_mod, "_OMP_THROTTLE_WARNED", False)
    monkeypatch.setattr(b_mod, "_LGB_OMP_THROTTLE_WARNED", False)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.delenv("OMP_THREAD_LIMIT", raising=False)
    with caplog.at_level(logging.WARNING, logger="prognos"):
        b_mod._warn_if_omp_throttled(4, check_omp_num_threads=False, backend="LightGBM")
        assert not caplog.records
        monkeypatch.setenv("OMP_THREAD_LIMIT", "1")
        b_mod._warn_if_omp_throttled(4, check_omp_num_threads=False, backend="LightGBM")
        b_mod._warn_if_omp_throttled(4, check_omp_num_threads=False, backend="LightGBM")
        assert len(caplog.records) == 1
        assert "OMP_THREAD_LIMIT=1" in caplog.records[0].message


def test_survival_boosting_tier1_options_round_trip(tmp_path: Path) -> None:
    """SurvivalXGBoost and SurvivalLightGBM honor Tier-1 max_bin, colsample_bynode, and save."""
    import warnings

    pdata = _synthetic_survival_data(n=240, seed=31)
    sp = pg.Split(test_fraction=0.25, folds=2)
    estimators: list[pg.extend.Estimator] = [
        pg.SurvivalXGBoost(
            method="discrete",
            n_intervals=5,
            n_trees=12,
            max_depth=3,
            learning_rate=0.1,
            colsample_bynode=0.5,
            max_bin=64,
            device="cpu",
        ),
        pg.SurvivalXGBoost(
            method="cox",
            n_trees=12,
            max_depth=3,
            learning_rate=0.1,
            colsample_bynode=0.5,
            max_bin=64,
            device="cpu",
        ),
        pg.SurvivalLightGBM(
            method="discrete",
            n_intervals=5,
            n_trees=12,
            num_leaves=15,
            learning_rate=0.1,
            min_child_samples=10,
            max_bin=63,
        ),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for idx, est in enumerate(estimators):
            res = pg.develop(
                SURV_PROBLEM, pdata, estimator=est, horizons=[180, 365], split=sp, seed=3
            )
            save_dir = tmp_path / f"surv_t1_{idx}"
            res.model.save(save_dir)
            loaded = pg.Model.load(save_dir)
            assert loaded.estimator == res.model.estimator
            p1 = pg.predict(res.model, pdata, rows=res.partition.test, horizons=[180, 365])
            p2 = pg.predict(loaded, pdata, rows=res.partition.test, horizons=[180, 365])
            for h in (180, 365):
                arr1 = np.asarray(p1.to_arrow().column(f"risk_{h}").to_numpy(), dtype=np.float64)
                arr2 = np.asarray(p2.to_arrow().column(f"risk_{h}").to_numpy(), dtype=np.float64)
                assert np.allclose(arr1, arr2, rtol=1e-12, atol=1e-12)


@pytest.mark.boosting
@pytest.mark.lightgbm
def test_survival_boosting_tier2_dct_exact_cox_tie_invariance_and_lgb_cox(tmp_path: Path) -> None:
    """Verify DCT vector-leaf survival, exact Breslow tie math, and LightGBM Cox round-trip."""
    import warnings

    from prognos._backends.survival_boosting import (
        _cox_breslow_grad_hess,
        _cox_breslow_nll,
        fit_survival_lightgbm,
        fit_survival_xgboost,
    )

    # 1. Exact Breslow math: sum(g)==0, tie permutation invariance, FD, bucket vs sorted parity
    rng = np.random.default_rng(77)
    n_cox = 200
    days_tied = rng.integers(1, 25, size=n_cox, dtype=np.int64)
    ev_tied = rng.random(n_cox) < 0.35
    eta = rng.normal(0.0, 0.8, size=n_cox)
    g1, h1 = _cox_breslow_grad_hess(eta, days_tied, ev_tied, max_day=int(days_tied.max()))
    assert abs(float(np.sum(g1))) < 1e-12

    perm = rng.permutation(n_cox)
    g_perm, h_perm = _cox_breslow_grad_hess(
        eta[perm], days_tied[perm], ev_tied[perm], max_day=int(days_tied.max())
    )
    assert np.allclose(g1[perm], g_perm, rtol=1e-12, atol=1e-12)
    assert np.allclose(h1[perm], h_perm, rtol=1e-12, atol=1e-12)

    # Bucketed vs sorted-fallback exact equivalence
    days_huge = days_tied + 200_000
    g_sort, h_sort = _cox_breslow_grad_hess(eta, days_huge, ev_tied, max_day=int(days_huge.max()))
    assert np.allclose(g1, g_sort, rtol=1e-12, atol=1e-12)
    assert np.allclose(h1, h_sort, rtol=1e-12, atol=1e-12)
    nll_b = _cox_breslow_nll(eta, days_tied, ev_tied, max_day=int(days_tied.max()))
    nll_s = _cox_breslow_nll(eta, days_huge, ev_tied, max_day=int(days_huge.max()))
    assert abs(nll_b - nll_s) < 1e-12

    # Central finite-difference check of gradient (from NLL) & exact diagonal Hessian (from g)
    n_ev = float(np.count_nonzero(ev_tied))
    eps_g = 1e-6
    for idx in (0, 17, 63, 149):
        e_p = eta.copy()
        e_m = eta.copy()
        e_p[idx] += eps_g
        e_m[idx] -= eps_g
        nll_p = _cox_breslow_nll(e_p, days_tied, ev_tied, max_day=int(days_tied.max())) * n_ev
        nll_m = _cox_breslow_nll(e_m, days_tied, ev_tied, max_day=int(days_tied.max())) * n_ev
        fd_g = (nll_p - nll_m) / (2.0 * eps_g)
        assert abs(fd_g - g1[idx]) < 1e-7

        g_p, _ = _cox_breslow_grad_hess(e_p, days_tied, ev_tied, max_day=int(days_tied.max()))
        g_m, _ = _cox_breslow_grad_hess(e_m, days_tied, ev_tied, max_day=int(days_tied.max()))
        fd_h = (g_p[idx] - g_m[idx]) / (2.0 * eps_g)
        assert abs(fd_h - h1[idx]) < 1e-8

    # 2. End-to-end SurvivalXGBoost(method="dct", n_basis=2/3), exact Cox XGB, and Cox LightGBM
    pdata = _synthetic_survival_data(n=320, seed=55, max_follow_up=365, with_labs=True)
    sp = pg.Split(test_fraction=0.25, folds=2)
    tier2_estimators: list[tuple[pg.extend.Estimator, str]] = [
        (
            pg.SurvivalXGBoost(
                method="dct",
                n_intervals=6,
                n_basis=3,
                n_trees=20,
                max_depth=3,
                learning_rate=0.1,
                reg_lambda=5.0,
                colsample_bynode=0.5,
                max_bin=64,
            ),
            "xgb_dct_r3",
        ),
        (
            pg.SurvivalXGBoost(
                method="dct",
                n_intervals=6,
                n_basis=2,
                n_trees=20,
                max_depth=3,
                learning_rate=0.1,
                reg_lambda=5.0,
                max_bin=64,
            ),
            "xgb_dct_r2",
        ),
        (
            pg.SurvivalXGBoost(
                method="cox",
                n_trees=20,
                max_depth=3,
                learning_rate=0.1,
                reg_lambda=5.0,
                max_bin=64,
            ),
            "xgb_cox_exact",
        ),
        (
            pg.SurvivalLightGBM(
                method="cox",
                n_trees=20,
                num_leaves=15,
                learning_rate=0.1,
                min_child_samples=10,
                reg_lambda=5.0,
                max_bin=63,
            ),
            "lgb_cox_exact",
        ),
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for est, tag in tier2_estimators:
            res = pg.develop(
                SURV_PROBLEM, pdata, estimator=est, horizons=[90, 180, 365], split=sp, seed=9
            )
            save_dir = tmp_path / f"surv_t2_{tag}"
            res.model.save(save_dir)
            loaded = pg.Model.load(save_dir)
            assert loaded.estimator == res.model.estimator
            p1 = pg.predict(res.model, pdata, rows=res.partition.test, horizons=[90, 180, 365])
            p2 = pg.predict(loaded, pdata, rows=res.partition.test, horizons=[90, 180, 365])
            t1 = p1.to_arrow()
            t2 = p2.to_arrow()
            r90 = np.asarray(t1.column("risk_90").to_numpy(), dtype=np.float64)
            r180 = np.asarray(t1.column("risk_180").to_numpy(), dtype=np.float64)
            r365 = np.asarray(t1.column("risk_365").to_numpy(), dtype=np.float64)
            # Monotonic survival risk across horizons & exact save/load parity
            assert np.all(r90 <= r180 + 1e-12)
            assert np.all(r180 <= r365 + 1e-12)
            assert np.all((r90 >= 0.0) & (r365 <= 1.0))
            for h in (90, 180, 365):
                a1 = np.asarray(t1.column(f"risk_{h}").to_numpy(), dtype=np.float64)
                a2 = np.asarray(t2.column(f"risk_{h}").to_numpy(), dtype=np.float64)
                assert np.allclose(a1, a2, rtol=1e-12, atol=1e-12)
            assert len(res.model.fitted_estimator.importance()) > 0
            assert res.model.fitted_estimator.importance() == pytest.approx(
                loaded.fitted_estimator.importance(), rel=1e-12
            )

    # 3. Cox residual offset + allow_zero_trees on both XGBoost and LightGBM
    mat_all = pdata.covariate_data.to_csr()
    ref_all = pdata.covariate_data.reference
    rids_all = np.asarray(pdata.population.column("row_id").to_numpy(), dtype=np.int64)
    out_all = np.asarray(pdata.population.column("outcome").to_numpy(), dtype=bool)
    days_all = np.asarray(pdata.population.column("days_at_risk").to_numpy(), dtype=np.int64)
    td_va = TrainingData(
        features=Features.from_csr(mat_all[240:], ref_all, row_ids=rids_all[240:]),
        outcome=out_all[240:],
        days_at_risk=days_all[240:],
        validation=None,
        seed=5,
        threads=1,
    )
    td_tr = TrainingData(
        features=Features.from_csr(mat_all[:240], ref_all, row_ids=rids_all[:240]),
        outcome=out_all[:240],
        days_at_risk=days_all[:240],
        validation=td_va,
        seed=5,
        threads=1,
    )
    f_xgb_cox = fit_survival_xgboost(
        pg.SurvivalXGBoost(
            method="cox", n_trees=10, max_depth=3, learning_rate=0.1, reg_lambda=1.0
        ),
        td_tr,
        train_margin=np.zeros(240, dtype=np.float64),
        val_margin=np.zeros(80, dtype=np.float64),
        allow_zero_trees=True,
    )
    f_lgb_cox = fit_survival_lightgbm(
        pg.SurvivalLightGBM(
            method="cox",
            n_trees=10,
            num_leaves=15,
            learning_rate=0.1,
            min_child_samples=10,
            reg_lambda=1.0,
        ),
        td_tr,
        train_init_score=np.zeros(240, dtype=np.float64),
        val_init_score=np.zeros(80, dtype=np.float64),
        allow_zero_trees=True,
    )
    assert f_xgb_cox.predict_margin(td_va.features).shape == (80,)
    assert f_lgb_cox.predict_margin(td_va.features).shape == (80,)


@pytest.mark.boosting
@pytest.mark.lightgbm
def test_survival_boosting_default_method_is_cox_end_to_end(tmp_path: Path) -> None:
    """Default SurvivalXGBoost() and SurvivalLightGBM() use exact Cox PH and round-trip cleanly."""
    import warnings

    pdata = _synthetic_survival_data(n=300, seed=17, max_follow_up=365, with_labs=True)
    sp = pg.Split(test_fraction=0.25, folds=2)

    for est, expected_cands in (
        (pg.SurvivalXGBoost(n_trees=20), 4),
        (pg.SurvivalLightGBM(n_trees=20, min_child_samples=10), 6),
    ):
        assert est.method == "cox"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = pg.develop(
                SURV_PROBLEM,
                pdata,
                estimator=est,
                horizons=[180, 365],
                split=sp,
                seed=17,
            )
        assert res.model.tuning is not None
        assert res.model.tuning.num_rows == expected_cands
        c_idx = res.evaluation["test"].metric("c_index").value
        assert c_idx is not None and c_idx > 0.65

        save_dir = tmp_path / type(est).__name__
        res.model.save(save_dir, min_cell_count=0)
        loaded = pg.Model.load(save_dir)
        p1 = pg.predict(res.model, pdata, rows=res.partition.test, horizons=[180, 365]).to_arrow()
        p2 = pg.predict(loaded, pdata, rows=res.partition.test, horizons=[180, 365]).to_arrow()
        for h in (180, 365):
            np.testing.assert_allclose(
                p1.column(f"risk_{h}").to_numpy(),
                p2.column(f"risk_{h}").to_numpy(),
                atol=1e-12,
            )


@pytest.mark.boosting
def test_dct_empty_tail_bins_unit_consistent_beta0() -> None:
    """DCT baseline beta0 shrinks empty tail bins to the global daily hazard, not 1.0/day."""
    rng = np.random.default_rng(123)
    n_tr, n_va = 300, 100
    x_tr = rng.normal(size=(n_tr, 4)).astype(np.float32)
    x_va = rng.normal(size=(n_va, 4)).astype(np.float32)
    days_tr = rng.integers(30, 301, size=n_tr, dtype=np.int64)
    days_tr[0] = 300
    days_va = rng.integers(30, 366, size=n_va, dtype=np.int64)
    days_va[:25] = 365
    y_tr = np.zeros(n_tr, dtype=bool)
    y_tr[rng.choice(n_tr, size=27, replace=False)] = True  # 9% train event rate
    y_va = np.zeros(n_va, dtype=bool)
    y_va[rng.choice(n_va, size=5, replace=False)] = True  # 5% val event rate

    ref = pa.Table.from_pylist(
        [
            {
                "covariate_id": 200 + j,
                "name": f"feat_{j}",
                "analysis": "MeasurementValues",
                "concept_id": 200 + j,
                "unit_concept_id": None,
                "value_concept_id": None,
                "window_start": -365,
                "window_end": -1,
                "is_binary": False,
                "missing_means_zero": False,
            }
            for j in range(4)
        ],
        schema=reference_schema(),
    )
    f_tr = Features.from_csr(csr_array(x_tr), ref, row_ids=np.arange(n_tr, dtype=np.int64))
    f_va = Features.from_csr(csr_array(x_va), ref, row_ids=np.arange(n_va, dtype=np.int64))
    td_va = TrainingData(
        features=f_va, outcome=y_va, days_at_risk=days_va, validation=None, seed=7, threads=1
    )
    td_tr = TrainingData(
        features=f_tr, outcome=y_tr, days_at_risk=days_tr, validation=td_va, seed=7, threads=1
    )
    spec = pg.SurvivalXGBoost(
        method="dct",
        binning="uniform",
        n_intervals=10,
        n_trees=20,
        max_depth=3,
        learning_rate=0.05,
        reg_lambda=5.0,
    )
    fitted = sb_mod.fit_survival_xgboost(spec, td_tr)
    assert fitted._base_log_hazards is not None
    # Empty tail bins (days > 300) must stay on the daily-hazard scale (<< 0.0), not ~0.0.
    assert float(np.max(fitted._base_log_hazards)) < -3.0

    risks = fitted.predict_risk(f_va, horizons=[180, 300, 365])
    assert np.all(np.isfinite(risks))
    assert np.all(np.diff(risks, axis=1) >= -1e-12)
    mean_180, mean_300, mean_365 = (float(np.mean(risks[:, j])) for j in range(3))
    # Risk at day 365 must stay reasonable (not explode to ~0.95), and earlier risks must not
    # collapse toward 0 due to delta_b0 compensating for an exploding tail bin.
    assert 0.015 < mean_180 < 0.25, f"mean_180={mean_180:.4f}"
    assert 0.03 < mean_300 < 0.35, f"mean_300={mean_300:.4f}"
    assert 0.04 < mean_365 < 0.40, f"mean_365={mean_365:.4f}"


@pytest.mark.lightgbm
def test_survival_lightgbm_streamed_poisson_subsampled_train_unsubsampled_val(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Streamed Poisson dval receives unit weights when train subsamples and val does not."""
    pdata = _synthetic_survival_data(n=520, seed=41, max_follow_up=365, with_labs=True)
    pop = pdata.population
    days = np.asarray(pop.column("days_at_risk").to_numpy(), dtype=np.int64)
    out = np.asarray(pop.column("outcome").to_numpy(), dtype=bool)
    rids = np.asarray(pop.column("row_id").to_numpy(), dtype=np.int64)
    mat = pdata.covariate_data.to_csr()
    ref = pdata.covariate_data.reference
    f_tr = Features.from_csr(mat[:420], ref, row_ids=rids[:420])
    f_va = Features.from_csr(mat[420:], ref, row_ids=rids[420:])
    td_va = TrainingData(
        features=f_va,
        outcome=out[420:],
        days_at_risk=days[420:],
        validation=None,
        seed=5,
        threads=1,
    )
    td_tr = TrainingData(
        features=f_tr,
        outcome=out[:420],
        days_at_risk=days[:420],
        validation=td_va,
        seed=5,
        threads=1,
    )
    # Train expands to ~1800 rows (> 700 -> subsampled with weights); val expands to ~430 (<= 700
    # -> unsubsampled with weight=None).
    edges = sb_mod._compute_cutpoints(days[:420], out[:420], 6, "quantile", max_day=int(days.max()))
    tr_plan = sb_mod._build_person_period_plan(
        days[:420], out[:420], edges, method="poisson", max_person_periods=700, seed=5
    )
    va_plan = sb_mod._build_person_period_plan(
        days[420:],
        out[420:],
        edges,
        method="poisson",
        max_person_periods=700,
        seed=6,
        base_offset_override=tr_plan.base_offset,
    )
    assert tr_plan.weight is not None
    assert va_plan.weight is None

    spec = pg.SurvivalLightGBM(
        method="poisson",
        n_intervals=6,
        max_person_periods=700,
        n_trees=25,
        num_leaves=15,
        learning_rate=0.08,
        reg_lambda=1.0,
        early_stopping_rounds=5,
    )
    fit_mono = sb_mod.fit_survival_lightgbm(spec, td_tr)
    r_mono = fit_mono.predict_risk(f_va, horizons=[90, 180, 365])

    orig_stream = sb_mod._build_streamed_lgb_dataset
    stream_calls = 0

    def _counting_stream(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        nonlocal stream_calls
        stream_calls += 1
        return orig_stream(*args, **kwargs)

    monkeypatch.setattr(sb_mod, "_PP_STREAM_ROWS", 100)
    monkeypatch.setattr(sb_mod, "_build_streamed_lgb_dataset", _counting_stream)
    fit_stream = sb_mod.fit_survival_lightgbm(spec, td_tr)
    r_stream = fit_stream.predict_risk(f_va, horizons=[90, 180, 365])
    monkeypatch.undo()

    assert stream_calls > 0
    assert fit_stream.best_rounds == fit_mono.best_rounds
    assert np.max(np.abs(r_mono - r_stream)) < 1e-10


@pytest.mark.boosting
@pytest.mark.lightgbm
def test_survival_cox_gbdt_report_item_22_uses_importance_not_linear_coefficients(
    tmp_path: Path,
) -> None:
    """Default Cox SurvivalXGBoost/LightGBM reports show importance + H0(t), not linear coefs."""
    import re
    import warnings

    pdata = _synthetic_survival_data(n=260, seed=19, max_follow_up=365, with_labs=True)
    sp = pg.Split(test_fraction=0.25, folds=2)
    for est in (
        pg.SurvivalXGBoost(n_trees=15, max_depth=3, reg_lambda=1.0),
        pg.SurvivalLightGBM(n_trees=15, num_leaves=15, min_child_samples=10, reg_lambda=1.0),
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = pg.develop(
                SURV_PROBLEM, pdata, estimator=est, horizons=[180, 365], split=sp, seed=19
            )
        report_path = res.report(tmp_path / f"{type(est).__name__}_cox_report.html")
        html = report_path.read_text(encoding="utf-8")
        match = re.search(r'id="item-22">(.*?)</section>', html, re.S)
        assert match is not None
        item_22 = match.group(1)
        assert "log-hazard coefficient" not in item_22
        assert "coefficient</th>" not in item_22
        assert "coefficient per unit as recorded" not in item_22
        assert "1 - exp(-H0(t) &#215; exp(f(x)))" in item_22
        assert "importance</th>" in item_22
        assert "cumulative baseline hazard" in item_22


def test_cox_val_calibration_shift_invariance_and_exact_1d_hessian() -> None:
    """_fit_cox_val_calibration is shift-invariant and uses the exact 1D Cox Hessian."""
    rng = np.random.default_rng(314)
    n_tr, n_va = 220, 90
    eta_tr = rng.normal(0.0, 0.9, size=n_tr)
    eta_va = rng.normal(0.0, 0.9, size=n_va)
    days_tr = rng.integers(1, 366, size=n_tr, dtype=np.int64)
    days_va = rng.integers(1, 366, size=n_va, dtype=np.int64)
    out_tr = rng.random(n_tr) < (1.0 / (1.0 + np.exp(-(eta_tr - 1.5))))
    out_va = rng.random(n_va) < (1.0 / (1.0 + np.exp(-(1.3 * eta_va - 1.5))))
    out_tr[0] = True
    out_va[0] = True

    # Verify exact 1D gradient and Hessian against central finite differences (bucketed & sorted).
    eta_c = eta_va - float(np.mean(eta_va))
    for day_offset in (0, 200_000):
        d_test = days_va + day_offset
        max_d = int(d_test.max())
        gamma0 = 1.15
        g1d, h1d = sb_mod._cox_breslow_1d_grad_hess(eta_c, gamma0, d_test, out_va, max_day=max_d)
        eps = 1e-6
        n_ev = float(np.count_nonzero(out_va))
        nll_p = (
            sb_mod._cox_breslow_nll((gamma0 + eps) * eta_c, d_test, out_va, max_day=max_d) * n_ev
        )
        nll_m = (
            sb_mod._cox_breslow_nll((gamma0 - eps) * eta_c, d_test, out_va, max_day=max_d) * n_ev
        )
        fd_g = (nll_p - nll_m) / (2.0 * eps)
        g_p, _ = sb_mod._cox_breslow_1d_grad_hess(
            eta_c, gamma0 + eps, d_test, out_va, max_day=max_d
        )
        g_m, _ = sb_mod._cox_breslow_1d_grad_hess(
            eta_c, gamma0 - eps, d_test, out_va, max_day=max_d
        )
        fd_h = (g_p - g_m) / (2.0 * eps)
        assert abs(g1d - fd_g) < 1e-7
        assert abs(h1d - fd_h) < 1e-7

    # Exact shift-invariance of gamma, O/E scale, and predicted risks for +5.0 and +100.0 shifts.
    g0, b0 = sb_mod._fit_cox_val_calibration(
        days_tr, out_tr, eta_tr, days_va, out_va, eta_va, max_day=365
    )
    r0 = b0.risk(g0 * eta_va, [90, 180, 365])
    for shift in (5.0, 100.0):
        gs, bs = sb_mod._fit_cox_val_calibration(
            days_tr,
            out_tr,
            eta_tr + shift,
            days_va,
            out_va,
            eta_va + shift,
            max_day=365,
        )
        assert gs == pytest.approx(g0, rel=1e-12, abs=1e-12)
        # Baseline hazard scales by exp(-gamma * shift), so O/E scale is identical.
        np.testing.assert_allclose(
            bs.cumulative * math.exp(gs * shift),
            b0.cumulative,
            rtol=1e-10,
            atol=1e-12,
        )
        rs = bs.risk(gs * (eta_va + shift), [90, 180, 365])
        np.testing.assert_allclose(rs, r0, rtol=1e-10, atol=1e-12)


@pytest.mark.lightgbm
def test_survival_lightgbm_cox_isolated_early_event_max_delta_step() -> None:
    """SurvivalLightGBM(method='cox') with reg_lambda=0, mcs=1 survives an isolated early event."""
    rng = np.random.default_rng(7)
    n = 200
    x = np.zeros((n, 3), dtype=np.float64)
    x[0, 0] = 1.0  # isolates early event rows
    x[1, 0] = 1.0
    x[:, 1] = rng.normal(size=n)
    x[:, 2] = (rng.random(n) < 0.3).astype(np.float64)
    days = rng.integers(50, 366, size=n, dtype=np.int64)
    days[0] = 1  # earliest possible isolated events
    days[1] = 2
    days[-1] = 365
    outcome = np.zeros(n, dtype=bool)
    outcome[0] = True
    outcome[1] = True
    outcome[2:20] = True

    ref = pa.Table.from_pylist(
        [
            {
                "covariate_id": 300 + j,
                "name": f"c_{j}",
                "analysis": "Concepts",
                "concept_id": 300 + j,
                "unit_concept_id": None,
                "value_concept_id": None,
                "window_start": -30,
                "window_end": -1,
                "is_binary": j != 1,
                "missing_means_zero": True,
            }
            for j in range(3)
        ],
        schema=reference_schema(),
    )
    feats = Features.from_csr(csr_array(x), ref, row_ids=np.arange(n, dtype=np.int64))
    td = TrainingData(
        features=feats, outcome=outcome, days_at_risk=days, validation=None, seed=3, threads=1
    )
    spec = pg.SurvivalLightGBM(
        method="cox",
        n_trees=40,
        num_leaves=15,
        learning_rate=0.3,
        reg_lambda=0.0,
        min_child_weight=0.0,
        min_child_samples=1,
    )
    fitted = sb_mod.fit_survival_lightgbm(spec, td)
    margins = fitted.predict_margin(feats)
    assert np.all(np.isfinite(margins))
    # With max_delta_step=1.0, each tree contributes at most learning_rate; without it, margins
    # explode to ~1e12 or crash LightGBM C++ on isolated early events.
    assert float(np.max(np.abs(margins))) <= 40 * 0.3 + 1e-6
    risks = fitted.predict_risk(feats, horizons=[1, 90, 365])
    assert risks.shape == (n, 3)
    assert np.all(np.isfinite(risks))
    assert np.all((risks >= 0.0) & (risks <= 1.0))
    assert np.all(np.diff(risks, axis=1) >= -1e-12)


@pytest.mark.boosting
@pytest.mark.lightgbm
def test_survival_boosting_p2_hardening_guards(tmp_path: Path) -> None:
    """Verify P2 fixes: residual-offset slope pinning, DCT JSON validation, horizons & n_trees=0."""
    import json

    # 1. _check_survival_horizons rejects bool and float with DataError
    for bad_h in ([True], [np.bool_(True)], [30.5], [30.0]):
        with pytest.raises(DataError):
            sb_mod._check_survival_horizons(bad_h, 365, estimator_name="SurvivalXGBoost")  # type: ignore[arg-type]

    # 2. SurvivalXGBoostFitted.importance() guards n_trees == 0 even if booster is present
    dummy_fitted = sb_mod.SurvivalXGBoostFitted(
        object(),
        method="cox",
        covariate_ids=[1, 2],
        n_trees=0,
        max_day=100,
    )
    assert dummy_fitted.importance() == {}

    # 3. Residual-offset Cox hook pins gamma=1.0 consistently between cox_slope and baseline
    pdata = _synthetic_survival_data(n=240, seed=61, max_follow_up=365, with_labs=False)
    pop = pdata.population
    days = np.asarray(pop.column("days_at_risk").to_numpy(), dtype=np.int64)
    out = np.asarray(pop.column("outcome").to_numpy(), dtype=bool)
    rids = np.asarray(pop.column("row_id").to_numpy(), dtype=np.int64)
    mat = pdata.covariate_data.to_csr()
    ref = pdata.covariate_data.reference
    f_tr = Features.from_csr(mat[:180], ref, row_ids=rids[:180])
    f_va = Features.from_csr(mat[180:], ref, row_ids=rids[180:])
    td_va = TrainingData(
        features=f_va,
        outcome=out[180:],
        days_at_risk=days[180:],
        validation=None,
        seed=2,
        threads=1,
    )
    td_tr = TrainingData(
        features=f_tr,
        outcome=out[:180],
        days_at_risk=days[:180],
        validation=td_va,
        seed=2,
        threads=1,
    )
    rng = np.random.default_rng(61)
    tr_off = rng.normal(0.0, 0.5, size=180)
    va_off = rng.normal(0.0, 0.5, size=60)
    fit_x = sb_mod.fit_survival_xgboost(
        pg.SurvivalXGBoost(
            method="cox", n_trees=10, max_depth=3, learning_rate=0.1, reg_lambda=1.0
        ),
        td_tr,
        train_margin=tr_off,
        val_margin=va_off,
    )
    assert fit_x._cox_slope == 1.0
    assert fit_x.baseline is not None
    _, exp_bx = sb_mod._fit_cox_val_calibration(
        days[:180],
        out[:180],
        fit_x.predict_margin(f_tr) + tr_off,
        days[180:],
        out[180:],
        fit_x.predict_margin(f_va) + va_off,
        max_day=int(days.max()),
        fit_slope=False,
    )
    np.testing.assert_allclose(fit_x.baseline.cumulative, exp_bx.cumulative, rtol=1e-12, atol=1e-12)

    fit_l = sb_mod.fit_survival_lightgbm(
        pg.SurvivalLightGBM(
            method="cox",
            n_trees=10,
            num_leaves=15,
            learning_rate=0.1,
            min_child_samples=10,
            reg_lambda=1.0,
        ),
        td_tr,
        train_init_score=tr_off,
        val_init_score=va_off,
    )
    assert fit_l._cox_slope == 1.0
    assert fit_l.baseline is not None
    _, exp_bl = sb_mod._fit_cox_val_calibration(
        days[:180],
        out[:180],
        fit_l.predict_margin(f_tr) + tr_off,
        days[180:],
        out[180:],
        fit_l.predict_margin(f_va) + va_off,
        max_day=int(days.max()),
        fit_slope=False,
    )
    np.testing.assert_allclose(fit_l.baseline.cumulative, exp_bl.cumulative, rtol=1e-12, atol=1e-12)

    # 4. Corrupted DCT JSON metadata raises DataError (never raw ValueError/TypeError)
    fit_dct = sb_mod.fit_survival_xgboost(
        pg.SurvivalXGBoost(
            method="dct", n_intervals=4, n_basis=2, n_trees=6, max_depth=2, reg_lambda=1.0
        ),
        td_tr,
    )
    dct_dir = tmp_path / "dct_corrupt"
    dct_dir.mkdir()
    fit_dct.save(dct_dir)
    header_path = dct_dir / "estimator.json"
    orig_header = json.loads(header_path.read_text(encoding="utf-8"))
    k_bins = len(orig_header["edges"]) - 1
    bad_mutations: list[dict[str, Any]] = [
        {"dct_basis": [[1.0, 2.0]] + [[1.0]] * (k_bins - 1)},  # ragged 2D list
        {"dct_basis": [["bad", 0.0]] * k_bins},  # non-numeric string
        {"dct_basis": [[True, 0.0]] * k_bins},  # boolean in basis
        {"base_log_hazards": [False] * k_bins},  # boolean in base_log_hazards
        {"base_log_hazards": ["oops"] * k_bins},  # string in base_log_hazards
    ]
    for mut in bad_mutations:
        corrupted = {**orig_header, **mut}
        header_path.write_text(json.dumps(corrupted), encoding="utf-8")
        with pytest.raises(DataError):
            sb_mod.load_survival_xgboost(dct_dir)
