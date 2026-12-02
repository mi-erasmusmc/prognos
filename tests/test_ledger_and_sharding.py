"""Tests for Phase 4a: Parquet ledger, compact models, ADR 0011 export, spawn workers, HPC CLI."""

from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import prognos as pg
from prognos._cli import main as cli_main
from prognos._errors import DataError, SpecError
from prognos._evaluation import evaluate
from prognos._model import Label, Predictions
from prognos._persistence import read_model
from prognos.covariates import Covariates, Demographics
from prognos.types import Execution, LedgerStorage, StudyLedger


def _synthetic_predictions(
    n: int,
    n_pos: int,
    *,
    seed: int = 0,
    label: Label = "test",
) -> Predictions:
    rng = np.random.default_rng(seed)
    outcome = np.zeros(n, dtype=np.bool_)
    outcome[:n_pos] = True
    rng.shuffle(outcome)
    risk = np.where(outcome, rng.uniform(0.45, 0.90, n), rng.uniform(0.05, 0.55, n))
    sex = np.where(np.arange(n) % 2 == 0, "female", "male")
    table = pa.table(
        {
            "row_id": pa.array(np.arange(n), pa.int64()),
            "person_id": pa.array(np.arange(n), pa.int64()),
            "index_date": pa.array(np.zeros(n, dtype="datetime64[D]"), pa.date32()),
            "outcome": pa.array(outcome),
            "days_at_risk": pa.array(np.full(n, 365), pa.int32()),
            "age": pa.array(rng.integers(35, 75, n), pa.int16()),
            "sex": pa.array(sex).dictionary_encode(),
            "risk": pa.array(risk),
        }
    )
    return Predictions._create(table, outcome_type="binary", horizons=[365], label=label)


@pytest.mark.cyclops
def test_study_ledger_multishard_compact_models_and_zero_refit_repair(
    cdm: pg.CdmDatabase, tmp_path: Path
) -> None:
    problem = pg.Problem(
        target=pg.Cohort(id=1),
        outcome=pg.Cohort(id=3),
        time_at_risk=pg.TimeAtRisk(start=1, end=365),
        name="gi_bleed",
    )
    data = pg.extract(problem, cdm, covariates=Covariates([Demographics()]))
    part = pg.split(data, pg.Split(folds=3), seed=7)
    m_ridge = pg.fit(
        pg.LogisticRegression(penalty="ridge", variance=0.1),
        data,
        part,
        seed=7,
    )
    m_lasso = pg.fit(
        pg.LogisticRegression(penalty="lasso", variance=0.5),
        data,
        part,
        seed=7,
    )
    preds_ridge = pg.predict(m_ridge, data, rows=part.test, label="test")
    preds_lasso = pg.predict(m_lasso, data, rows=part.test, label="test")
    ev_ridge_none = evaluate(preds_ridge, ci="none", detail="metrics_only", subgroups=("sex",))
    ev_lasso_ana = evaluate(preds_lasso, ci="analytical", detail="metrics_only", subgroups=("sex",))

    ledger_dir = tmp_path / "bench_ledger"
    # Shard A writes ridge + a transient failure that will later succeed; Shard B writes lasso.
    with StudyLedger(ledger_dir, shard_id="shard_a", study_name="bench", flush_every=1) as l_a:
        l_a.save_partition("split_v1", part)
        l_a.record_failure(
            "run_ridge",
            stage="fit",
            error="RuntimeError",
            message="transient local path /secret/db",
            analysis_name="ridge_run",
            database="eunomia",
        )
        assert l_a.n_failures == 1
        l_a.record(
            "run_ridge",
            analysis_name="ridge_run",
            model=m_ridge,
            evaluation=ev_ridge_none,
            attrition=data.attrition,
            database="eunomia",
            metadata={"task_id": "gi_bleed", "budget": 100, "ordering": 0, "method": "ridge"},
            save_model="compact",
            fingerprint="fp_v1",
            split_hash="split_v1",
            study_position=0,
        )
        assert l_a.is_done("run_ridge", fingerprint="fp_v1")
        with pytest.raises(DataError, match="fingerprint"):
            l_a.is_done("run_ridge", fingerprint="fp_changed", on_changed="stop")
        assert not l_a.is_done("run_ridge", fingerprint="fp_changed", on_changed="rerun")

    with StudyLedger(ledger_dir, shard_id="shard_b", study_name="bench", flush_every=1) as l_b:
        l_b.record(
            "run_lasso",
            analysis_name="lasso_run",
            model=m_lasso,
            evaluation=ev_lasso_ana,
            attrition=data.attrition,
            database="eunomia",
            metadata={"task_id": "gi_bleed", "budget": 100, "ordering": 0, "method": "lasso"},
            save_model="compact",
            fingerprint="fp_v1",
            split_hash="split_v1",
            study_position=1,
        )

    reader = StudyLedger(ledger_dir)
    assert reader.n_runs == 2
    # Transient failure for run_ridge was superseded by its later successful record!
    assert reader.n_failures == 0

    # Metadata keys are unpacked as typed columns on .runs()
    runs_tbl = reader.runs()
    assert {"task_id", "budget", "ordering", "method"} <= set(runs_tbl.column_names)
    assert runs_tbl["method"].to_pylist() == ["ridge", "lasso"]

    # Compact model deduplication: ONLY ONE reference parquet exists, and model dirs omit
    # covariates.parquet + have 0-row covariate_summary.parquet.
    ref_files = list((ledger_dir / "references").glob("*.parquet"))
    assert len(ref_files) == 1
    for m_dir in (ledger_dir / "models").iterdir():
        assert not (m_dir / "covariates.parquet").exists()
        assert pq.read_table(m_dir / "covariate_summary.parquet").num_rows == 0
        # External ingestion (allow_local=False) strictly refuses shared_reference.
        with pytest.raises(DataError, match="shared_reference"):
            read_model(m_dir, allow_local=False)

    # Zero-refit metric repair: reload compact model + saved partition -> evaluate with
    # ci="analytical" -> upsert_metrics without refitting!
    reloaded_model = reader.load_model("run_ridge")
    reloaded_part = reader.load_partition("split_v1")
    re_preds = pg.predict(reloaded_model, data, rows=reloaded_part.test, label="test")
    assert np.allclose(
        re_preds.to_arrow()["risk"].to_numpy(zero_copy_only=False),
        preds_ridge.to_arrow()["risk"].to_numpy(zero_copy_only=False),
        atol=1e-12,
    )
    re_eval = evaluate(re_preds, ci="analytical", detail="metrics_only", subgroups=("sex",))
    with StudyLedger(ledger_dir, shard_id="repair") as repair_ledger:
        repair_ledger.upsert_metrics("run_ridge", re_eval, label="test", eval_hash="eval_v2")

    metrics_after = reader.metrics(label="test", metric="auroc").to_pylist()
    ridge_overall = [
        r for r in metrics_after if r["run_id"] == "run_ridge" and r["subgroup"] is None
    ]
    assert len(ridge_overall) == 1
    assert ridge_overall[0]["lower"] is not None
    assert ridge_overall[0]["upper"] is not None

    # Export with include_models=True produces self-contained shareable models!
    archive = tmp_path / "exported_with_models.zip"
    reader.export(archive, min_cell_count=5, include_models=True)
    with zipfile.ZipFile(archive) as zf:
        names = set(zf.namelist())
        assert "manifest.json" in names
        assert "runs.parquet" in names
        assert "metrics.parquet" in names
        cov_parquets = [
            n for n in names if n.startswith("models/") and n.endswith("/covariates.parquet")
        ]
        assert len(cov_parquets) == 2


def test_export_ledger_adr0011_cross_budget_spacing_and_collect_multisite(
    tmp_path: Path,
) -> None:
    # Build two sites' ledgers for the SAME study identity; site_a includes a tightly spaced
    # nested budget pair (100 -> 102, delta=2 < 5) and a failure with sensitive message text.
    site_a_dir = tmp_path / "site_a"
    site_b_dir = tmp_path / "site_b"
    identity = "study_id_abc123"

    with StudyLedger(
        site_a_dir, study_name="lc_study", study_identity=identity, database="site_a"
    ) as la:
        # Nested budgets on ordering 0: n=100 (e=20), n=102 (e=22) -> delta=2 < 5!
        # And n=150 (e=35) -> delta=48 >= 5 from 102 (safe!).
        ev_100 = evaluate(_synthetic_predictions(100, 20, seed=1, label="train"), ci="none")
        ev_102 = evaluate(_synthetic_predictions(102, 22, seed=2, label="train"), ci="none")
        ev_150 = evaluate(_synthetic_predictions(150, 35, seed=3, label="train"), ci="none")
        la.record(
            "b100",
            analysis_name="task1/n100/ord0/ridge",
            evaluation=ev_100,
            database="site_a",
            metadata={"task_id": "task1", "ordering": 0, "budget": 100},
            save_model="none",
            study_position=0,
        )
        la.record(
            "b102",
            analysis_name="task1/n102/ord0/ridge",
            evaluation=ev_102,
            database="site_a",
            metadata={"task_id": "task1", "ordering": 0, "budget": 102},
            save_model="none",
            study_position=1,
        )
        la.record(
            "b150",
            analysis_name="task1/n150/ord0/ridge",
            evaluation=ev_150,
            database="site_a",
            metadata={"task_id": "task1", "ordering": 0, "budget": 150},
            save_model="none",
            study_position=2,
        )
        la.record_failure(
            "failed_run",
            stage="fit",
            error="DataError",
            message="PRIVATE_SCHEMA.person_id=99999",
            analysis_name="task1/broken",
            database="site_a",
        )

    with StudyLedger(
        site_b_dir, study_name="lc_study", study_identity=identity, database="site_b"
    ) as lb:
        ev_b = evaluate(_synthetic_predictions(150, 35, seed=4, label="train"), ci="none")
        lb.record(
            "b150",
            analysis_name="task1/n150/ord0/ridge",
            evaluation=ev_b,
            database="site_b",
            metadata={"task_id": "task1", "ordering": 0, "budget": 150},
            save_model="none",
            study_position=2,
        )

    zip_a = tmp_path / "site_a.zip"
    zip_b = tmp_path / "site_b.zip"
    StudyLedger(site_a_dir).export(zip_a, min_cell_count=5)
    StudyLedger(site_b_dir).export(zip_b, min_cell_count=5)

    # Verify site_a.zip ADR 0011 suppression:
    # 1. b100 (differs by 2 from b102) MUST have n=None, n_outcomes=None, metrics suppressed!
    # 2. b102 and b150 (differs by 48 >= 5) remain unsuppressed!
    # 3. failure message MUST be redacted to ""!
    with zipfile.ZipFile(zip_a) as zf:
        manifest = json.loads(zf.read("manifest.json"))
        assert manifest["schema"] == "prognos.results/1.1"
        assert manifest["format"] == "parquet"
        evals_a = pq.read_table(zf.open("evaluations.parquet")).to_pylist()
        metrics_a = pq.read_table(zf.open("metrics.parquet")).to_pylist()
        fails_a = pq.read_table(zf.open("failures.parquet")).to_pylist()

    by_id_eval = {r["run_id"]: r for r in evals_a}
    assert by_id_eval["b100"]["n"] is None
    assert by_id_eval["b100"]["n_outcomes"] is None
    assert by_id_eval["b102"]["n"] == 102
    assert by_id_eval["b150"]["n"] == 150

    b100_auroc = next(
        r
        for r in metrics_a
        if r["run_id"] == "b100" and r["metric"] == "auroc" and r["subgroup"] is None
    )
    assert b100_auroc["value"] is None and b100_auroc["reason"] == "suppressed"
    b150_auroc = next(
        r
        for r in metrics_a
        if r["run_id"] == "b150" and r["metric"] == "auroc" and r["subgroup"] is None
    )
    assert b150_auroc["value"] is not None

    assert len(fails_a) == 1
    assert fails_a[0]["message"] == ""

    # Multi-site pg.collect() merges Parquet exports lazily into StudyResult!
    combined = pg.collect([zip_a, zip_b])
    assert combined.n_developments == 4
    assert combined.failures.num_rows == 1
    assert combined.failures["message"].to_pylist() == [""]
    compared = combined.compare("auroc", label="train")
    assert compared.num_rows == 5  # 4 runs + 1 failure
    assert set(compared["database"].to_pylist()) == {"site_a", "site_b"}

    # Select filters cleanly
    only_b = combined.select(database="site_b")
    assert only_b.n_developments == 1
    assert only_b.failures.num_rows == 0

    # Duplicate database refused
    with pytest.raises(DataError, match="same database"):
        pg.collect([zip_a, zip_a])


@pytest.mark.cyclops
def test_run_spawn_workers_and_ledger_storage_exact_parity(
    cdm: pg.CdmDatabase, tmp_path: Path
) -> None:
    problem = pg.Problem(
        target=pg.Cohort(id=1),
        outcome=pg.Cohort(id=3),
        time_at_risk=pg.TimeAtRisk(start=1, end=365),
        name="gi_bleed",
    )
    study = pg.Study.learning_curve(
        name="lc_parity",
        problems=[problem],
        estimators={
            "ridge": pg.LogisticRegression(penalty="ridge", variance=0.1),
            "lasso": pg.LogisticRegression(penalty="lasso", variance=0.5),
        },
        covariates=[Covariates([Demographics()])],
        outcome_budgets=[80, 140],
        orderings=2,
        split=pg.Split(test_fraction=0.25, folds=3),
        ci="analytical",
        detail="metrics_only",
        seed=11,
    )
    assert len(study.analyses) == 8

    # Serial baseline (standard directory mode)
    serial = pg.run(study, cdm, output=tmp_path / "serial", workers=1)

    # Spawn workers=2 + LedgerStorage (compact models, test-only eval)
    ledger_res = pg.run(
        study,
        cdm,
        output=tmp_path / "ledger_parallel",
        workers=2,
        storage=LedgerStorage(models="compact", evaluate_labels=("test",), flush_every=2),
        execution=Execution(workers=2, threads_per_worker=1),
    )
    assert ledger_res.n_developments == 8
    assert ledger_res.failures.num_rows == 0
    assert ledger_res.ledger is not None

    # Accessing .developments on lazy StudyResult refuses eager materialization
    with pytest.raises(DataError, match="lazy"):
        _ = ledger_res.developments

    # Exact bit-for-bit ADR 0018 parity between serial directory run and spawn workers=2 ledger!
    s_cmp = {r["analysis"]: r["value"] for r in serial.compare("auroc", label="test").to_pylist()}
    p_cmp = {
        r["analysis"]: r["value"] for r in ledger_res.compare("auroc", label="test").to_pylist()
    }
    assert set(s_cmp) == set(p_cmp)
    for name, s_val in s_cmp.items():
        p_val = p_cmp[name]
        if s_val is None:
            assert p_val is None
        else:
            assert p_val is not None
            assert math.isclose(s_val, p_val, rel_tol=0.0, abs_tol=1e-12), (name, s_val, p_val)

    # Also test directory mode with workers=2 (in-memory return) matches serial!
    dir_par = pg.run(study, cdm, workers=2)
    assert dir_par.n_developments == 8
    d_cmp = {r["analysis"]: r["value"] for r in dir_par.compare("auroc", label="test").to_pylist()}
    assert d_cmp == s_cmp


@pytest.mark.cyclops
def test_two_phase_hpc_cli_extract_shard_export_workflow(
    eunomia_file: Path, tmp_path: Path
) -> None:
    problem = pg.Problem(
        target=pg.Cohort(id=1),
        outcome=pg.Cohort(id=3),
        time_at_risk=pg.TimeAtRisk(start=1, end=365),
        name="gi_bleed",
    )
    study = pg.Study.learning_curve(
        name="hpc_lc",
        problems=[problem],
        estimators={
            "ridge": pg.LogisticRegression(penalty="ridge", variance=0.1),
            "lasso": pg.LogisticRegression(penalty="lasso", variance=0.5),
        },
        covariates=[Covariates([Demographics()])],
        outcome_budgets=[80, 140],
        orderings=2,
        split=pg.Split(test_fraction=0.25, folds=3),
        ci="analytical",
        detail="metrics_only",
        seed=5,
    )
    study_dir = tmp_path / "study"
    study.save(study_dir)

    site_toml = tmp_path / "site.toml"
    site_toml.write_text(
        f'connection = "{eunomia_file.as_posix()}"\n'
        'cdm_schema = "main"\n'
        'cohort_schema = "main"\n'
        'cohort_table = "cohort"\n'
        'name = "eunomia_hpc"\n',
        encoding="utf-8",
    )

    out_dir = tmp_path / "hpc_out"

    # Phase A: extract-only with DB credentials (no fitting, no zip!)
    rc_ext = cli_main(
        [
            "run",
            str(study_dir),
            "--site",
            str(site_toml),
            "--output",
            str(out_dir),
            "--extract-only",
        ]
    )
    assert rc_ext == 0
    assert (out_dir / "cache" / "cache_manifest.json").is_file()
    assert not list(out_dir.glob("*.zip"))

    # Phase B: two independent cache-only shards WITHOUT --site (zero DB credentials!)
    rc_s1 = cli_main(
        ["run", str(study_dir), "--output", str(out_dir), "--cache-only", "--shard", "1/2"]
    )
    assert rc_s1 == 0
    assert (out_dir / "ledger" / "shards" / "shard_0001_of_0002").is_dir()
    assert not list(out_dir.glob("*.zip"))  # shards NEVER emit partial zips!

    rc_s2 = cli_main(
        ["run", str(study_dir), "--output", str(out_dir), "--cache-only", "--shard", "2/2"]
    )
    assert rc_s2 == 0
    assert (out_dir / "ledger" / "shards" / "shard_0002_of_0002").is_dir()
    assert not list(out_dir.glob("*.zip"))

    # Phase C: single-source ADR 0011 export across merged shards!
    final_zip = tmp_path / "hpc_final.zip"
    rc_exp = cli_main(["export", str(out_dir), "--output", str(final_zip), "--min-cell-count", "5"])
    assert rc_exp == 0
    assert final_zip.is_file()

    # Phase D: collect into lazy StudyResult & verify all 8 analyses present
    collected = pg.collect([final_zip])
    assert collected.n_developments == 8
    assert collected.failures.num_rows == 0
    assert collected.compare("auroc").num_rows == 8

    # Guard: invalid --shard syntax returns exit code 2
    assert (
        cli_main(
            ["run", str(study_dir), "--output", str(out_dir), "--cache-only", "--shard", "3/2"]
        )
        == 2
    )
    # Guard: missing --site without --cache-only returns exit code 2
    assert cli_main(["run", str(study_dir), "--output", str(out_dir)]) == 2


def test_study_result_display_truncates_at_25_rows(tmp_path: Path) -> None:
    ledger_dir = tmp_path / "big_display"
    ev = evaluate(_synthetic_predictions(120, 30, seed=1, label="test"), ci="none")
    with StudyLedger(ledger_dir, study_name="many_runs", database="db1", flush_every=50) as ledger:
        for i in range(32):
            ledger.record(
                f"run_{i:02d}",
                analysis_name=f"analysis_{i:02d}",
                evaluation=ev,
                database="db1",
                save_model="none",
                study_position=i,
            )
    archive = tmp_path / "many.zip"
    StudyLedger(ledger_dir).export(archive, min_cell_count=5)
    collected = pg.collect([archive])
    assert collected.n_developments == 32
    text = str(collected)
    assert "... and 7 more rows" in text
    assert "analysis_00" in text
    assert "analysis_24" in text
    assert "analysis_25" not in text
    html_out = collected._repr_html_()
    assert "and 7 more rows" in html_out


def test_ledger_storage_and_execution_validation() -> None:
    with pytest.raises(SpecError):
        LedgerStorage(models="invalid")  # ty: ignore[invalid-argument-type]
    with pytest.raises(SpecError):
        LedgerStorage(evaluate_labels=())
    with pytest.raises(SpecError):
        Execution(shard=(0, 4))
    with pytest.raises(SpecError):
        Execution(shard=(5, 4))
    with pytest.raises(SpecError):
        Execution(mode="bad")  # ty: ignore[invalid-argument-type]


def test_ledger_export_include_models_rejects_unshareable_sklearn(tmp_path: Path) -> None:
    """StudyLedger.export(include_models=True) enforces the SklearnClassifier shareability guard."""
    sk_linear = pytest.importorskip("sklearn.linear_model")

    with pg.eunomia() as cdm:
        prob = pg.Problem(
            target=pg.Cohort(1),
            outcome=pg.Cohort(3),
            time_at_risk=pg.TimeAtRisk(1, 365),
        )
        res = pg.develop(
            prob,
            cdm,
            covariates=Covariates([Demographics()]),
            estimator=pg.SklearnClassifier(sk_linear.LogisticRegression(max_iter=200)),
            split=pg.Split(test_fraction=0.25, folds=2),
            bootstrap_samples=0,
        )

    ledger_dir = tmp_path / "sklearn_ledger"
    with StudyLedger(ledger_dir, study_name="sk_study", database="eunomia") as ledger:
        ledger.record(
            "sk_run",
            analysis_name="sk_run",
            evaluations=res.evaluation,
            model=res.model,
            database="eunomia",
            save_model="full",
        )

    # Metrics-only export succeeds.
    metrics_zip = tmp_path / "metrics_only.zip"
    StudyLedger(ledger_dir).export(metrics_zip, min_cell_count=5, include_models=False)
    assert metrics_zip.is_file()

    # Including unshareable SklearnClassifier models must be refused.
    with pytest.raises(DataError, match="SklearnClassifier"):
        StudyLedger(ledger_dir).export(
            tmp_path / "with_models.zip", min_cell_count=5, include_models=True
        )


def test_cli_run_cache_only_accepts_extensions_flag() -> None:
    """prognos run parses --extensions alongside --cache-only without --site."""
    from prognos._cli import _parser

    ns = _parser().parse_args(
        [
            "run",
            "study_dir",
            "--output",
            "out_dir",
            "--cache-only",
            "--extensions",
            "pkg_alpha",
            "pkg_beta",
        ]
    )
    assert ns.cache_only is True
    assert ns.site is None
    assert ns.extensions == ["pkg_alpha", "pkg_beta"]
