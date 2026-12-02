"""Tests for Phase 3: log_loss, analytical SEs (DeLong/Obuchowski/Huber-White), and metrics_only."""

from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pyarrow as pa
import pytest
from numpy.typing import NDArray

import prognos as pg
from prognos._codec import _encode_object, spec_hash
from prognos._errors import DataError, SpecError
from prognos._evaluation import evaluate
from prognos._metrics import BINARY_METRICS
from prognos._model import Predictions
from prognos.covariates import Covariates, Demographics


def _binary_predictions(
    n: int = 800,
    *,
    seed: int = 0,
    persons: NDArray[np.int64] | None = None,
    risk: NDArray[np.float64] | None = None,
    outcome: NDArray[np.bool_] | None = None,
) -> Predictions:
    rng = np.random.default_rng(seed)
    if risk is None:
        eta = rng.normal(-1.1, 1.0, size=n)
        risk = 1.0 / (1.0 + np.exp(-eta))
    if outcome is None:
        outcome = rng.random(n) < risk
    if persons is None:
        persons = np.arange(n, dtype=np.int64)
    table = pa.table(
        {
            "row_id": pa.array(np.arange(n), pa.int64()),
            "person_id": pa.array(persons, pa.int64()),
            "index_date": pa.array(np.zeros(n, dtype="datetime64[D]"), pa.date32()),
            "outcome": pa.array(outcome),
            "days_at_risk": pa.array(np.full(n, 365), pa.int32()),
            "age": pa.array(rng.integers(30, 80, n), pa.int16()),
            "sex": pa.array(rng.choice(["female", "male"], n)).dictionary_encode(),
            "risk": pa.array(risk),
        }
    )
    return Predictions._create(table, outcome_type="binary", horizons=[365], label="test")


def _survival_predictions(
    n: int = 300,
    *,
    seed: int = 0,
    few_events_at_early_horizon: bool = False,
) -> Predictions:
    rng = np.random.default_rng(seed)
    lp = rng.normal(scale=0.7, size=n)
    t_event = rng.exponential(800.0 / np.exp(lp))
    t_censor = rng.uniform(120.0, 400.0, n)
    day = np.minimum(np.maximum(1, np.ceil(np.minimum(t_event, t_censor))).astype(np.int64), 365)
    event = (t_event <= t_censor) & (day <= 365)
    if few_events_at_early_horizon:
        # Force exactly 2 events by horizon 90 while keeping plenty of events by horizon 365.
        early = np.flatnonzero(event & (day <= 90))
        if early.size > 2:
            day[early[2:]] = 250
        elif early.size < 2:
            need = 2 - early.size
            cand = np.flatnonzero(event & (day > 90))[:need]
            day[cand] = 45
        horizons = (90, 365)
    else:
        horizons = (180, 365)
    grid = (60, 180, 365)
    cols: dict[str, pa.Array] = {
        "row_id": pa.array(np.arange(n), pa.int64()),
        "person_id": pa.array(np.arange(n), pa.int64()),
        "index_date": pa.array(np.zeros(n, dtype="datetime64[D]"), pa.date32()),
        "outcome": pa.array(event),
        "days_at_risk": pa.array(day, pa.int32()),
        "age": pa.array(rng.integers(30, 80, n), pa.int16()),
        "sex": pa.array(rng.choice(["female", "male"], n)).dictionary_encode(),
    }
    for h in horizons:
        cols[f"risk_{h}"] = pa.array(-np.expm1(-(h / 800.0) * np.exp(lp)))
    for g in grid:
        cols[f"risk_grid_{g}"] = pa.array(-np.expm1(-(g / 800.0) * np.exp(lp)))
    return Predictions._create(
        pa.table(cols),
        outcome_type="survival",
        horizons=horizons,
        label="test",
        grid=grid,
    )


def _delong_bruteforce_se(risk: NDArray[np.float64], outcome: NDArray[np.bool_]) -> float:
    """Reference O(N1 * N0) unclustered DeLong SE for AUROC (supports ties)."""
    pos = risk[outcome]
    neg = risk[~outcome]
    m, n = pos.size, neg.size
    cmp = (pos[:, None] > neg[None, :]).astype(np.float64) + 0.5 * (
        pos[:, None] == neg[None, :]
    ).astype(np.float64)
    v10 = cmp.mean(axis=1)
    v01 = cmp.mean(axis=0)
    auc = float(cmp.mean())
    s10 = float(np.sum((v10 - auc) ** 2)) / (m - 1)
    s01 = float(np.sum((v01 - auc) ** 2)) / (n - 1)
    return math.sqrt(s10 / m + s01 / n)


@pytest.mark.cyclops
def test_log_loss_definition_and_tuning(cdm: pg.CdmDatabase) -> None:
    rng = np.random.default_rng(42)
    risk = np.concatenate([[0.0, 1.0], rng.uniform(0.01, 0.99, size=198)])
    outcome = rng.random(200) < np.clip(risk, 0.05, 0.95)
    preds = _binary_predictions(200, risk=risk, outcome=outcome)
    ev = evaluate(preds, ci="none", subgroups=())

    p = np.clip(risk, 1e-15, 1.0 - 1e-15)
    y = outcome.astype(np.float64)
    expected_ll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    got_ll = ev.metric("log_loss").value
    assert got_ll is not None
    assert math.isclose(got_ll, expected_ll, rel_tol=1e-12, abs_tol=1e-12)

    # Tuning(metric="log_loss") is accepted and runs cleanly.
    problem = pg.Problem(
        target=pg.Cohort(id=1),
        outcome=pg.Cohort(id=3),
        time_at_risk=pg.TimeAtRisk(start=1, end=365),
    )
    data = pg.extract(problem, cdm, covariates=Covariates([Demographics()]))
    part = pg.split(data, pg.Split(folds=3), seed=7)
    fitted = pg.fit(
        pg.LogisticRegression(penalty="ridge", variance=pg.Choice([0.01, 0.1, 1.0])),
        data,
        part,
        tuning=pg.Tuning(metric="log_loss"),
        seed=7,
    )
    assert fitted.tuning is not None
    assert sum(bool(r.get("selected")) for r in fitted.tuning.to_pylist()) == 1


def test_analytical_delong_matches_bruteforce_and_bootstrap_unclustered() -> None:
    rng = np.random.default_rng(101)
    n = 600
    # Include deliberate risk ties to exercise the tie-handling branch.
    raw_eta = rng.normal(-0.8, 1.1, size=n)
    raw_eta[:60] = np.round(raw_eta[:60], 1)
    risk = 1.0 / (1.0 + np.exp(-raw_eta))
    outcome = rng.random(n) < risk
    preds = _binary_predictions(n, risk=risk, outcome=outcome)

    ana = evaluate(preds, ci="analytical", subgroups=(), confidence_level=0.95)
    boot = evaluate(preds, ci="bootstrap", bootstrap_samples=2000, subgroups=(), seed=13)
    assert ana.ci_method == "analytical"
    assert boot.ci_method == "bootstrap"

    # Exact DeLong parity to 1e-12
    z = NormalDist().inv_cdf(0.975)
    ref_se = _delong_bruteforce_se(risk, outcome)
    auroc = ana.metric("auroc")
    assert auroc.value is not None and auroc.lower is not None and auroc.upper is not None
    expected_lo = max(0.0, auroc.value - z * ref_se)
    expected_hi = min(1.0, auroc.value + z * ref_se)
    assert math.isclose(auroc.lower, expected_lo, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(auroc.upper, expected_hi, rel_tol=0.0, abs_tol=1e-12)

    # Analytical CIs agree closely with 2000-rep bootstrap across all closed-form metrics.
    for name in (
        "auroc",
        "brier",
        "log_loss",
        "observed_minus_expected",
        "observed_expected_ratio",
        "calibration_in_the_large",
        "calibration_slope",
    ):
        a_m = ana.metric(name)
        b_m = boot.metric(name)
        assert a_m.lower is not None and a_m.upper is not None
        assert b_m.lower is not None and b_m.upper is not None
        a_width = a_m.upper - a_m.lower
        b_width = b_m.upper - b_m.lower
        assert a_width > 0.0
        # Within 15% relative CI width agreement for N=600, B=2000.
        assert abs(a_width - b_width) / b_width < 0.15, f"{name}: ana={a_width}, boot={b_width}"

    # AUPRC and brier_scaled have no closed-form SE -> lower/upper stay None.
    for no_se in ("auprc", "brier_scaled"):
        m = ana.metric(no_se)
        assert m.value is not None
        assert m.lower is None and m.upper is None


def test_analytical_clustered_obuchowski_and_sandwich_match_person_bootstrap() -> None:
    """Multi-entry correlated persons: clustered analytical SEs track person-bootstrap SEs
    and are strictly larger than naive unclustered SEs."""
    rng = np.random.default_rng(202)
    n_persons = 250
    reps_per_person = 4
    # Person-level latent risk and shared outcome propensity create strong within-person clustering.
    person_eta = rng.normal(-0.7, 1.0, size=n_persons)
    person_risk = 1.0 / (1.0 + np.exp(-person_eta))
    person_outcome = rng.random(n_persons) < person_risk

    persons = np.repeat(np.arange(n_persons, dtype=np.int64), reps_per_person)
    risk = np.clip(
        np.repeat(person_risk, reps_per_person)
        + rng.normal(0.0, 0.02, size=n_persons * reps_per_person),
        1e-4,
        1.0 - 1e-4,
    )
    # 90% same outcome across a person's repeated entries -> strong intra-cluster correlation.
    flip = rng.random(n_persons * reps_per_person) < 0.10
    outcome = np.repeat(person_outcome, reps_per_person) ^ flip

    clustered_preds = _binary_predictions(persons.size, persons=persons, risk=risk, outcome=outcome)
    naive_preds = _binary_predictions(
        persons.size,
        persons=np.arange(persons.size, dtype=np.int64),
        risk=risk,
        outcome=outcome,
    )

    ana_clust = evaluate(clustered_preds, ci="analytical", subgroups=())
    ana_naive = evaluate(naive_preds, ci="analytical", subgroups=())
    boot_clust = evaluate(
        clustered_preds, ci="bootstrap", bootstrap_samples=2000, subgroups=(), seed=9
    )

    for name in (
        "auroc",
        "brier",
        "log_loss",
        "observed_minus_expected",
        "observed_expected_ratio",
        "calibration_in_the_large",
        "calibration_slope",
    ):
        c_m = ana_clust.metric(name)
        n_m = ana_naive.metric(name)
        b_m = boot_clust.metric(name)
        assert c_m.lower is not None and c_m.upper is not None
        assert n_m.lower is not None and n_m.upper is not None
        assert b_m.lower is not None and b_m.upper is not None
        w_clust = c_m.upper - c_m.lower
        w_naive = n_m.upper - n_m.lower
        w_boot = b_m.upper - b_m.lower
        # Clustered SE must exceed naive unclustered SE under positive within-person correlation.
        assert w_clust > w_naive * 1.2, f"{name}: clustered={w_clust}, naive={w_naive}"
        # Clustered analytical CI tracks person-bootstrap CI closely.
        assert abs(w_clust - w_boot) / w_boot < 0.18, f"{name}: clustered={w_clust}, boot={w_boot}"


def test_analytical_degenerate_separation_and_single_cluster_return_none() -> None:
    # Complete separation: AUROC == 1.0 with zero variance -> must NOT emit [1.0, 1.0].
    n = 100
    risk = np.linspace(0.05, 0.95, n)
    outcome = risk >= 0.50
    sep_preds = _binary_predictions(n, risk=risk, outcome=outcome)
    ev = evaluate(sep_preds, ci="analytical", subgroups=())
    auroc = ev.metric("auroc")
    assert auroc.value == 1.0
    assert auroc.lower is None and auroc.upper is None

    # Single-person cluster (g_total == 1) -> all CIs are None.
    one_person = _binary_predictions(
        n,
        persons=np.zeros(n, dtype=np.int64),
        risk=risk,
        outcome=outcome,
    )
    ev_one = evaluate(one_person, ci="analytical", subgroups=())
    for name in BINARY_METRICS:
        m = ev_one.metric(name)
        assert m.lower is None and m.upper is None


def test_ci_and_bootstrap_samples_conflict_matrix_and_survival_warning() -> None:
    preds = _binary_predictions(120, seed=5)
    with pytest.raises(SpecError):
        evaluate(preds, ci="bootstrap", bootstrap_samples=0)
    with pytest.raises(SpecError):
        evaluate(preds, ci="analytical", bootstrap_samples=50)
    with pytest.raises(SpecError):
        evaluate(preds, ci="none", bootstrap_samples=50)

    # Allowed combinations:
    ev_ana = evaluate(preds, ci="analytical", bootstrap_samples=0, subgroups=())
    assert ev_ana.ci_method == "analytical"
    assert ev_ana.bootstrap_samples == 0
    assert ev_ana.metric("auroc").lower is not None

    ev_none = evaluate(preds, ci="none", subgroups=())
    assert ev_none.ci_method == "none"
    assert ev_none.bootstrap_samples == 0
    assert ev_none.metric("auroc").lower is None

    # Survival ci="analytical" warns and leaves CIs as None.
    surv = _survival_predictions(200, seed=3)
    with pytest.warns(UserWarning, match="Analytical"):
        ev_surv = evaluate(surv, ci="analytical", subgroups=())
    assert ev_surv.ci_method == "analytical"
    c_idx = ev_surv.metric("c_index")
    assert c_idx.value is not None
    assert c_idx.lower is None and c_idx.upper is None
    auc_h = ev_surv.metric("auc_at_horizon", horizon=365)
    assert auc_h.value is not None
    assert auc_h.lower is None and auc_h.upper is None


def test_metrics_only_binary_and_survival_with_adr0011_suppression(tmp_path: Path) -> None:
    # Binary metrics_only
    b_preds = _binary_predictions(240, seed=8)
    b_full = evaluate(b_preds, ci="analytical", detail="full", subgroups=("sex",))
    b_fast = evaluate(b_preds, ci="analytical", detail="metrics_only", subgroups=("sex",))
    assert b_fast.detail == "metrics_only"
    assert b_fast.calibration.num_rows == 0
    assert b_fast.calibration_curve.num_rows == 0
    assert b_fast.thresholds.num_rows == 0
    assert b_fast.calibration.schema == b_full.calibration.schema
    assert b_fast.calibration_curve.schema == b_full.calibration_curve.schema
    assert b_fast.thresholds.schema == b_full.thresholds.schema

    fast_metric_names = set(b_fast.metrics["metric"].to_pylist())
    assert "log_loss" in fast_metric_names
    assert "ici" not in fast_metric_names
    assert "e50" not in fast_metric_names
    assert "e90" not in fast_metric_names
    assert math.isclose(
        b_fast.metric("auroc").value or 0.0,
        b_full.metric("auroc").value or 0.0,
        abs_tol=1e-12,
    )

    with pytest.raises(DataError, match="metrics_only"):
        b_fast.plot("calibration")
    with pytest.raises(DataError, match="metrics_only"):
        b_fast.plot("roc")

    # Survival metrics_only: integrated_brier STILL computed AND ADR 0011 small-cell suppression
    # at horizon 90 (2 events < 5) still hides horizon-90 metrics locally and in export!
    s_preds = _survival_predictions(250, seed=11, few_events_at_early_horizon=True)
    s_fast = evaluate(
        s_preds,
        ci="none",
        detail="metrics_only",
        subgroups=("sex",),
    )
    assert s_fast.detail == "metrics_only"
    assert s_fast.calibration.num_rows == 0
    assert s_fast.calibration_curve.num_rows == 0
    assert s_fast.thresholds.num_rows == 0
    ibs = s_fast.metric("integrated_brier")
    assert ibs.value is not None and math.isfinite(ibs.value)

    # Horizon 90 has 2 events (< min_cell_count=5) -> suppressed in export!
    archive = tmp_path / "surv_metrics_only.zip"
    s_fast.export(archive, min_cell_count=5)
    with zipfile.ZipFile(archive) as zf:
        ev_csv = zf.read("evaluation.csv").decode("utf-8")
        metric_csv = zf.read("metric.csv").decode("utf-8")
    assert "metrics_only" in ev_csv
    # Every horizon=90 row must have empty value (suppressed by _horizon_counts!).
    for line in metric_csv.splitlines()[1:]:
        parts = line.split(",")
        # metric.csv columns: metric,value,lower,upper,horizon,subgroup,reason
        if parts[4] == "90":
            assert parts[1] == "", f"Expected horizon 90 metric to be suppressed: {line}"


@pytest.mark.cyclops
def test_analysis_spec_hash_and_persistence_round_trip(cdm: pg.CdmDatabase, tmp_path: Path) -> None:
    problem = pg.Problem(
        target=pg.Cohort(id=1),
        outcome=pg.Cohort(id=3),
        time_at_risk=pg.TimeAtRisk(start=1, end=365),
    )
    a_default = pg.Analysis(problem=problem)
    a_explicit_default = pg.Analysis(problem=problem, ci=None, detail="full")
    assert spec_hash(a_default) == spec_hash(a_explicit_default)
    encoded = _encode_object(a_default, for_hash=True)
    assert "ci" not in encoded
    assert "detail" not in encoded

    a_fast = pg.Analysis(
        problem=problem,
        covariates=Covariates([Demographics()]),
        estimator=pg.LogisticRegression(penalty="ridge", variance=0.1),
        split=pg.Split(folds=3),
        seed=5,
        ci="analytical",
        detail="metrics_only",
    )
    assert spec_hash(a_fast) != spec_hash(a_default)

    res = pg.develop(a_fast, cdm)
    test_ev = res.evaluation["test"]
    assert test_ev.ci_method == "analytical"
    assert test_ev.detail == "metrics_only"
    assert test_ev.metric("log_loss").value is not None
    assert test_ev.metric("auroc").lower is not None

    saved_dir = tmp_path / "dev_saved"
    res.save(saved_dir)
    loaded = pg.DevelopmentResult.load(saved_dir)
    loaded_ev = loaded.evaluation["test"]
    assert loaded_ev.ci_method == "analytical"
    assert loaded_ev.detail == "metrics_only"
    assert loaded_ev.metric("log_loss").value == test_ev.metric("log_loss").value

    meta = json.loads((saved_dir / "result.json").read_text(encoding="utf-8"))
    assert meta["evaluation"]["test"]["ci_method"] == "analytical"
    assert meta["evaluation"]["test"]["detail"] == "metrics_only"
