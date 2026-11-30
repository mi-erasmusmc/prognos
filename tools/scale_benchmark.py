"""Milestone 9 scale benchmark and budget checker for prognos.

Generates synthetic disk-backed ``PredictionData`` at realistic OMOP covariate density
(~200 non-zeros per person, skewed prevalence, true signal covariates, ~5% outcome rate),
then times and measures peak resident memory (``VmHWM``) across the real prognos pipeline:

    Parquet covariates -> covariate_summary -> split -> fit -> predict -> evaluate

Tiers (selected via ``--tier``):
    - ``smoke``:   10,000 persons x   5,000 covariates (~2M nnz)   — fast CI check
    - ``ci``:     100,000 persons x  20,000 covariates (~20M nnz)  — nightly budget check
    - ``1m``:   1,000,000 persons x  50,000 covariates (~200M nnz) — 1M realistic-density tier
    - ``5m``:   5,000,000 persons x 100,000 covariates (~1B nnz)   — 1B non-zeros tier
    - ``20m``: 20,000,000 persons x 100,000 covariates (~4B nnz)   — 20M target scale tier

Usage:
    uv run python tools/scale_benchmark.py --tier ci --check-budgets
    uv run python tools/scale_benchmark.py --tier 1m --threads 8 --out /tmp/scale_1m.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

try:
    import resource
except ImportError:  # Windows has no POSIX resource module.
    resource = None  # type: ignore[assignment]

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import prognos as pg
from prognos._data import Attrition, AttritionStep, CovariateData, PredictionData
from prognos._db.covariates import covariates_schema, reference_schema
from prognos._db.population import SEX_CATEGORIES, population_schema
from prognos._engine.cache import spec_hash
from prognos._provenance import capture_provenance


@dataclass(frozen=True, slots=True)
class ScaleTier:
    """Configuration and nightly regression budgets for one scale tier."""

    name: str
    n_rows: int
    n_cols: int
    nnz_per_row: int
    n_signal: int
    chunk_rows: int
    # Budgets (None means record-only unless overridden)
    max_total_s: float | None
    max_peak_gb: float | None
    min_auroc: float = 0.72


TIERS: dict[str, ScaleTier] = {
    "smoke": ScaleTier(
        name="smoke",
        n_rows=10_000,
        n_cols=5_000,
        nnz_per_row=120,
        n_signal=60,
        chunk_rows=5_000,
        max_total_s=60.0,
        max_peak_gb=2.5,
    ),
    "ci": ScaleTier(
        name="ci",
        n_rows=100_000,
        n_cols=20_000,
        nnz_per_row=200,
        n_signal=120,
        chunk_rows=25_000,
        max_total_s=240.0,
        max_peak_gb=6.0,
    ),
    "1m": ScaleTier(
        name="1m",
        n_rows=1_000_000,
        n_cols=50_000,
        nnz_per_row=200,
        n_signal=150,
        chunk_rows=50_000,
        max_total_s=900.0,
        max_peak_gb=20.0,
    ),
    "5m": ScaleTier(
        name="5m",
        n_rows=5_000_000,
        n_cols=100_000,
        nnz_per_row=200,
        n_signal=200,
        chunk_rows=50_000,
        max_total_s=None,
        max_peak_gb=48.0,
    ),
    "20m": ScaleTier(
        name="20m",
        n_rows=20_000_000,
        n_cols=100_000,
        nnz_per_row=200,
        n_signal=200,
        chunk_rows=50_000,
        max_total_s=None,
        max_peak_gb=None,
    ),
}


def _mem_gb() -> tuple[float, float]:
    """Return ``(current_rss_gb, peak_hwm_gb)`` for this process."""
    rss_kb = 0
    hwm_kb = 0
    status = Path("/proc/self/status")
    if status.is_file():
        for line in status.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                rss_kb = int(line.split()[1])
            elif line.startswith("VmHWM:"):
                hwm_kb = int(line.split()[1])
        return rss_kb / (1024.0 * 1024.0), hwm_kb / (1024.0 * 1024.0)
    if resource is None:
        return 0.0, 0.0
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    divisor = (1024.0**3) if sys.platform == "darwin" else (1024.0**2)
    return peak / divisor, peak / divisor


def _build_alias_table(probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build Walker's O(1) alias sampling tables for a discrete probability vector."""
    n = probs.size
    scaled = probs * n
    prob = np.zeros(n, dtype=np.float64)
    alias = np.zeros(n, dtype=np.int32)
    small = [int(i) for i in np.flatnonzero(scaled < 1.0)]
    large = [int(i) for i in np.flatnonzero(scaled >= 1.0)]
    while small and large:
        s = small.pop()
        g = large.pop()
        prob[s] = scaled[s]
        alias[s] = g
        scaled[g] = (scaled[g] + scaled[s]) - 1.0
        if scaled[g] < 1.0:
            small.append(g)
        else:
            large.append(g)
    for idx in large:
        prob[idx] = 1.0
    for idx in small:
        prob[idx] = 1.0
    return prob, alias


def _sample_alias(
    rng: np.random.Generator,
    prob: np.ndarray,
    alias: np.ndarray,
    size: int,
) -> np.ndarray:
    """Draw ``size`` integer indices in O(size) time using Walker's alias tables."""
    k = rng.integers(0, prob.size, size=size, dtype=np.int32)
    u = rng.random(size, dtype=np.float64)
    return np.where(u < prob[k], k, alias[k]).astype(np.int32, copy=False)


def _generate_disk_backed_dataset(
    tier: ScaleTier,
    work_dir: Path,
    *,
    seed: int,
) -> tuple[PredictionData, dict[str, Any]]:
    """Stream synthetic realistic-density covariates to Parquet and wrap as PredictionData."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    # Skewed OMOP-like prevalence distribution (Zipf/lognormal tail).
    ranks = np.arange(1, tier.n_cols + 1, dtype=np.float64)
    weights = 1.0 / np.power(ranks + 25.0, 0.85)
    probs = weights / weights.sum()
    alias_prob, alias_idx = _build_alias_table(probs)

    # Choose signal covariates from moderately frequent features so synthetic risk has clear signal.
    pool_hi = min(tier.n_cols, max(tier.n_signal * 6, 300))
    signal_cols = np.sort(
        rng.choice(np.arange(5, pool_hi, dtype=np.int32), size=tier.n_signal, replace=False)
    )
    beta = np.zeros(tier.n_cols, dtype=np.float64)
    beta[signal_cols] = rng.normal(0.0, 0.9, size=tier.n_signal)

    cov_ids = np.arange(1, tier.n_cols + 1, dtype=np.int64)
    # 98% binary condition/drug indicators, 2% numeric measurements (every 50th column).
    is_binary = (cov_ids % 50) != 0
    missing_means_zero = np.ones(tier.n_cols, dtype=np.bool_)

    ref_table = pa.table(
        {
            "covariate_id": pa.array(cov_ids, type=pa.int64()),
            "name": pa.array([f"sim_cov_{i}" for i in range(1, tier.n_cols + 1)], type=pa.string()),
            "analysis": pa.array(
                ["sim_binary" if b else "sim_numeric" for b in is_binary.tolist()],
                type=pa.string(),
            ),
            "concept_id": pa.array(cov_ids, type=pa.int64()),
            "window_start": pa.array(np.full(tier.n_cols, -365, dtype=np.int32), type=pa.int32()),
            "window_end": pa.array(np.full(tier.n_cols, -1, dtype=np.int32), type=pa.int32()),
            "is_binary": pa.array(is_binary, type=pa.bool_()),
            "missing_means_zero": pa.array(missing_means_zero, type=pa.bool_()),
            "unit_concept_id": pa.nulls(tier.n_cols, type=pa.int64()),
            "value_concept_id": pa.nulls(tier.n_cols, type=pa.int64()),
        },
        schema=reference_schema(),
    )

    cov_path = work_dir / "covariates.parquet"
    cov_schema = covariates_schema()
    eta = np.zeros(tier.n_rows, dtype=np.float64)
    total_nnz = 0
    # Draw slightly above target to account for deduplication within a row.
    draws_per_row = math.ceil(tier.nnz_per_row * 1.12)

    with pq.ParquetWriter(cov_path, cov_schema, compression="zstd") as writer:
        for start in range(0, tier.n_rows, tier.chunk_rows):
            end = min(start + tier.chunk_rows, tier.n_rows)
            m = end - start
            cols_raw = _sample_alias(rng, alias_prob, alias_idx, m * draws_per_row)
            rows_local = np.repeat(np.arange(m, dtype=np.int32), draws_per_row)

            # Sort by (row, col) and deduplicate pairs in vectorized NumPy.
            keys = (rows_local.astype(np.int64) << 32) | cols_raw.astype(np.int64)
            order = np.argsort(keys, kind="quicksort")
            keys_sorted = keys[order]
            keep = np.empty(keys_sorted.size, dtype=np.bool_)
            keep[0] = True
            keep[1:] = keys_sorted[1:] != keys_sorted[:-1]
            uniq_keys = keys_sorted[keep]
            del keys, order, keys_sorted, keep, cols_raw, rows_local

            u_local = (uniq_keys >> 32).astype(np.int32)
            u_col = (uniq_keys & 0xFFFFFFFF).astype(np.int32)
            del uniq_keys

            vals = np.ones(u_col.size, dtype=np.float64)
            num_mask = ~is_binary[u_col]
            if bool(np.any(num_mask)):
                vals[num_mask] = rng.uniform(0.5, 3.0, size=int(np.count_nonzero(num_mask)))

            # Accumulate linear predictor for true outcome generation.
            contrib = beta[u_col] * vals
            nz = contrib != 0.0
            if bool(np.any(nz)):
                np.add.at(eta[start:end], u_local[nz], contrib[nz])

            row_ids_abs = (u_local.astype(np.int64) + start).astype(np.int32)
            cov_ids_abs = (u_col.astype(np.int64) + 1).astype(np.int64)
            batch_tbl = pa.table(
                {
                    "row_id": pa.array(row_ids_abs, type=pa.int32()),
                    "covariate_id": pa.array(cov_ids_abs, type=pa.int64()),
                    "value": pa.array(vals, type=pa.float64()),
                    "day_offset": pa.nulls(row_ids_abs.size, type=pa.int32()),
                },
                schema=cov_schema,
            )
            writer.write_table(batch_tbl)
            total_nnz += int(batch_tbl.num_rows)
            del u_local, u_col, vals, contrib, nz, row_ids_abs, cov_ids_abs, batch_tbl

    # Calibrate intercept via bisection so true prevalence is ~5%.
    lo, hi = -20.0, 20.0
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        if float(np.mean(1.0 / (1.0 + np.exp(-(eta + mid))))) > 0.05:
            hi = mid
        else:
            lo = mid
    intercept = 0.5 * (lo + hi)
    p_event = 1.0 / (1.0 + np.exp(-(eta + intercept)))
    outcome = rng.random(tier.n_rows) < p_event
    del eta, p_event

    row_ids = np.arange(tier.n_rows, dtype=np.int32)
    person_ids = np.arange(1, tier.n_rows + 1, dtype=np.int64)
    epoch_days = (date(2020, 1, 1) - date(1970, 1, 1)).days
    index_dates = pa.array(
        (epoch_days + rng.integers(0, 365, size=tier.n_rows, dtype=np.int32)),
        type=pa.date32(),
    )
    follow_up = rng.integers(30, 366, size=tier.n_rows, dtype=np.int32)
    days_to_outcome = np.where(
        outcome,
        rng.integers(1, np.maximum(follow_up, 2), dtype=np.int32),
        0,
    )
    days_at_risk = np.where(outcome, days_to_outcome, follow_up).astype(np.int32)
    follow_up_complete = (follow_up == 365) | outcome
    age = rng.integers(25, 85, size=tier.n_rows, dtype=np.int16)
    sex_idx = rng.integers(0, 2, size=tier.n_rows, dtype=np.int8)
    sex = pa.DictionaryArray.from_arrays(
        pa.array(sex_idx, type=pa.int8()),
        pa.array(SEX_CATEGORIES, type=pa.string()),
    )

    pop_table = pa.table(
        {
            "row_id": pa.array(row_ids, type=pa.int32()),
            "person_id": pa.array(person_ids, type=pa.int64()),
            "index_date": index_dates,
            "outcome": pa.array(outcome, type=pa.bool_()),
            "days_to_outcome": pa.array(days_to_outcome, mask=~outcome, type=pa.int32()),
            "days_at_risk": pa.array(days_at_risk, type=pa.int32()),
            "follow_up_complete": pa.array(follow_up_complete, type=pa.bool_()),
            "days_of_prior_observation": pa.array(
                np.full(tier.n_rows, 730, dtype=np.int32), type=pa.int32()
            ),
            "age": pa.array(age, type=pa.int16()),
            "sex": sex,
            "race": pa.nulls(tier.n_rows, type=pa.string()),
            "ethnicity": pa.nulls(tier.n_rows, type=pa.string()),
        },
        schema=population_schema(),
    )

    n_outcomes = int(np.count_nonzero(outcome))
    problem = pg.Problem(
        target=pg.Cohort(1, name="sim_target"),
        outcome=pg.Cohort(2, name="sim_outcome"),
        time_at_risk=pg.TimeAtRisk(1, 365),
        name=f"scale_{tier.name}",
    )
    cov_spec = pg.Covariates(())
    attrition = Attrition._create(
        (
            AttritionStep(
                step="supplied",
                description="Synthetic scale benchmark dataset",
                entries=tier.n_rows,
                persons=tier.n_rows,
                outcomes=n_outcomes,
                removed_entries=0,
                removed_persons=0,
            ),
        )
    )
    cov_data = CovariateData._create(
        ref_table,
        n_rows=tier.n_rows,
        path=cov_path,
        all_cols_in_reference=True,
    )
    pred_data = PredictionData._create(
        problem=problem,
        covariates=cov_spec,
        population=pop_table,
        attrition=attrition,
        covariate_data=cov_data,
        source=None,
        provenance=capture_provenance(
            spec_hash=spec_hash({"problem": problem, "covariates": cov_spec}),
            source=None,
            seed=seed,
        ),
    )

    gen_s = time.perf_counter() - t0
    rss_gb, peak_gb = _mem_gb()
    parquet_mb = cov_path.stat().st_size / (1024.0 * 1024.0)
    info = {
        "wall_s": round(gen_s, 3),
        "n_rows": tier.n_rows,
        "n_cols": tier.n_cols,
        "n_outcomes": n_outcomes,
        "outcome_rate": round(n_outcomes / max(tier.n_rows, 1), 5),
        "total_nnz": total_nnz,
        "nnz_per_row": round(total_nnz / max(tier.n_rows, 1), 1),
        "parquet_mb": round(parquet_mb, 1),
        "rss_gb": round(rss_gb, 3),
        "peak_gb": round(peak_gb, 3),
    }
    return pred_data, info


def default_fixed_variance(n_rows: int) -> float:
    """Scale fixed L1 prior variance as O(1/N) so penalty scales with sqrt(N)."""
    return min(0.01, 1000.0 / max(n_rows, 1))


def run_benchmark(
    tier: ScaleTier,
    *,
    threads: int,
    seed: int,
    estimator_name: str,
    tune_variance: bool,
    run_cox: bool,
    variance: float | None = None,
    profile: bool = False,
    max_fold_workers: int | None = None,
) -> dict[str, Any]:
    """Execute one scale benchmark tier and return structured timing and memory metrics."""
    import threading

    import prognos._backends.cyclops as _cyc_mod

    work_dir = Path(tempfile.mkdtemp(prefix=f"prognos_scale_{tier.name}_"))
    profile_events: list[dict[str, Any]] = []
    prev_max_workers = os.environ.get("PROGNOS_MAX_FOLD_WORKERS")
    if max_fold_workers is not None:
        os.environ["PROGNOS_MAX_FOLD_WORKERS"] = str(max_fold_workers)
    if profile:
        prof_lock = threading.Lock()

        def _sink(ev: dict[str, Any]) -> None:
            with prof_lock:
                profile_events.append(ev)
            print(f"[profile:{tier.name}] {ev}", flush=True)

        _cyc_mod.set_profile_sink(_sink)
    try:
        data, gen_info = _generate_disk_backed_dataset(tier, work_dir, seed=seed)
        gc.collect()
        print(
            f"[scale:{tier.name}] generated {gen_info['n_rows']:,} rows x {gen_info['n_cols']:,} "
            f"cols, {gen_info['total_nnz']:,} nnz ({gen_info['nnz_per_row']}/row, "
            f"{gen_info['parquet_mb']:.1f} MB Parquet) in {gen_info['wall_s']:.2f}s "
            f"(peak={gen_info['peak_gb']:.2f} GB)",
            flush=True,
        )

        stages: dict[str, Any] = {"generate": gen_info}
        t_pipe0 = time.perf_counter()

        # 1. Streaming covariate summary
        t0 = time.perf_counter()
        summary_tbl = data.covariate_summary()
        dt = time.perf_counter() - t0
        rss_gb, peak_gb = _mem_gb()
        stages["covariate_summary"] = {
            "wall_s": round(dt, 3),
            "rows": int(summary_tbl.num_rows),
            "rss_gb": round(rss_gb, 3),
            "peak_gb": round(peak_gb, 3),
        }
        del summary_tbl
        _cyc_mod.release_allocator_memory()
        print(
            f"[scale:{tier.name}] covariate_summary wall={dt:.2f}s peak={peak_gb:.2f} GB",
            flush=True,
        )

        # 2. Split by person
        t0 = time.perf_counter()
        partition = pg.split(data, pg.Split(test_fraction=0.25, folds=3), seed=seed)
        dt = time.perf_counter() - t0
        rss_gb, peak_gb = _mem_gb()
        stages["split"] = {
            "wall_s": round(dt, 3),
            "n_train": int(partition.train.size),
            "n_test": int(partition.test.size),
            "rss_gb": round(rss_gb, 3),
            "peak_gb": round(peak_gb, 3),
        }

        # 3. Fit primary estimator
        fixed_var = default_fixed_variance(tier.n_rows) if variance is None else float(variance)
        if estimator_name == "logistic":
            est: Any = (
                pg.LogisticRegression(penalty="lasso")
                if tune_variance
                else pg.LogisticRegression(penalty="lasso", variance=fixed_var)
            )
        elif estimator_name == "lightgbm":
            est = pg.LightGBM(n_trees=100, num_leaves=31, learning_rate=0.1)
        elif estimator_name == "xgboost":
            est = pg.XGBoost(n_trees=100, max_depth=6, learning_rate=0.1)
        else:
            raise ValueError(f"Unsupported estimator: {estimator_name!r}")

        t0 = time.perf_counter()
        model = pg.fit(est, data, partition, seed=seed, threads=threads)
        fit_s = time.perf_counter() - t0
        rss_gb, peak_gb = _mem_gb()
        n_used = 0 if model.importance is None else int(model.importance.num_rows)
        is_linear = estimator_name == "logistic"
        stages[f"fit_{estimator_name}"] = {
            "wall_s": round(fit_s, 3),
            "tuned": tune_variance if is_linear else False,
            "variance": (None if tune_variance else fixed_var) if is_linear else None,
            "n_used": n_used,
            "rss_gb": round(rss_gb, 3),
            "peak_gb": round(peak_gb, 3),
        }
        var_desc = ("tuned" if tune_variance else f"var={fixed_var:g}") if is_linear else "default"
        print(
            f"[scale:{tier.name}] fit({estimator_name}, {var_desc}) "
            f"wall={fit_s:.2f}s n_used={n_used} peak={peak_gb:.2f} GB",
            flush=True,
        )

        # 4. Predict on held-out test set
        t0 = time.perf_counter()
        pred = pg.predict(model, data, rows=partition.test)
        pred_s = time.perf_counter() - t0
        rss_gb, peak_gb = _mem_gb()
        stages["predict_test"] = {
            "wall_s": round(pred_s, 3),
            "n_test": int(partition.test.size),
            "rss_gb": round(rss_gb, 3),
            "peak_gb": round(peak_gb, 3),
        }

        # 5. Evaluate (no bootstrap for scale wall-clock clarity)
        t0 = time.perf_counter()
        ev = pg.evaluate(pred, bootstrap_samples=0)
        eval_s = time.perf_counter() - t0
        auroc = float(ev.metric("auroc").value or 0.0)
        brier = float(ev.metric("brier").value or 0.0)
        rss_gb, peak_gb = _mem_gb()
        stages["evaluate_test"] = {
            "wall_s": round(eval_s, 3),
            "auroc": round(auroc, 5),
            "brier": round(brier, 5),
            "rss_gb": round(rss_gb, 3),
            "peak_gb": round(peak_gb, 3),
        }
        print(
            f"[scale:{tier.name}] predict={pred_s:.2f}s evaluate={eval_s:.2f}s "
            f"auroc={auroc:.4f} brier={brier:.4f} peak={peak_gb:.2f} GB",
            flush=True,
        )

        # 6. Save & load round-trip
        t0 = time.perf_counter()
        model_dir = work_dir / "saved_model"
        model.save(model_dir)
        loaded = pg.Model.load(model_dir)
        save_load_s = time.perf_counter() - t0
        rss_gb, peak_gb = _mem_gb()
        stages["save_load"] = {
            "wall_s": round(save_load_s, 3),
            "n_used": 0 if loaded.importance is None else int(loaded.importance.num_rows),
            "rss_gb": round(rss_gb, 3),
            "peak_gb": round(peak_gb, 3),
        }
        del model, loaded, pred, ev
        gc.collect()

        # 7. Optional Cox survival fit + predict + evaluate
        if run_cox:
            t0 = time.perf_counter()
            cox_est = (
                pg.CoxRegression(penalty="lasso")
                if tune_variance
                else pg.CoxRegression(penalty="lasso", variance=fixed_var)
            )
            cox_model = pg.fit(cox_est, data, partition, horizons=[365], seed=seed, threads=threads)
            cox_fit_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            cox_pred = pg.predict(cox_model, data, rows=partition.test, horizons=[365])
            cox_ev = pg.evaluate(cox_pred, bootstrap_samples=0)
            cox_eval_s = time.perf_counter() - t0
            c_idx = float(cox_ev.metric("c_index").value or 0.0)
            rss_gb, peak_gb = _mem_gb()
            stages["cox"] = {
                "fit_wall_s": round(cox_fit_s, 3),
                "predict_eval_wall_s": round(cox_eval_s, 3),
                "variance": None if tune_variance else fixed_var,
                "c_index": round(c_idx, 5),
                "n_used": 0 if cox_model.importance is None else int(cox_model.importance.num_rows),
                "rss_gb": round(rss_gb, 3),
                "peak_gb": round(peak_gb, 3),
            }
            print(
                f"[scale:{tier.name}] cox fit={cox_fit_s:.2f}s pred+eval={cox_eval_s:.2f}s "
                f"c_index={c_idx:.4f} n_used={stages['cox']['n_used']} peak={peak_gb:.2f} GB",
                flush=True,
            )

        pipeline_s = time.perf_counter() - t_pipe0
        _, final_peak_gb = _mem_gb()
        report: dict[str, Any] = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "prognos_version": pg.__version__,
            "tier": tier.name,
            "threads": threads,
            "max_fold_workers": max_fold_workers,
            "seed": seed,
            "estimator": estimator_name,
            "tuned": tune_variance,
            "pipeline_wall_s": round(pipeline_s, 3),
            "peak_vmhwm_gb": round(final_peak_gb, 3),
            "bytes_per_nnz_peak": round(
                (final_peak_gb * (1024.0**3)) / max(gen_info["total_nnz"], 1), 2
            ),
            "budgets": {
                "max_total_s": tier.max_total_s,
                "max_peak_gb": tier.max_peak_gb,
                "min_auroc": tier.min_auroc,
            },
            "stages": stages,
        }
        if profile:
            report["profile"] = profile_events
        return report
    finally:
        if profile:
            _cyc_mod.set_profile_sink(None)
        if max_fold_workers is not None:
            if prev_max_workers is None:
                os.environ.pop("PROGNOS_MAX_FOLD_WORKERS", None)
            else:
                os.environ["PROGNOS_MAX_FOLD_WORKERS"] = prev_max_workers
        shutil.rmtree(work_dir, ignore_errors=True)


def check_budgets(report: dict[str, Any]) -> list[str]:
    """Return a list of budget violations (empty when every budget is respected)."""
    violations: list[str] = []
    budgets = report["budgets"]
    max_s = budgets.get("max_total_s")
    max_gb = budgets.get("max_peak_gb")
    min_auc = budgets.get("min_auroc")
    if max_s is not None and report["pipeline_wall_s"] > max_s:
        violations.append(f"pipeline_wall_s {report['pipeline_wall_s']:.2f}s > budget {max_s:.2f}s")
    if max_gb is not None and report["peak_vmhwm_gb"] > max_gb:
        violations.append(
            f"peak_vmhwm_gb {report['peak_vmhwm_gb']:.2f} GB > budget {max_gb:.2f} GB"
        )
    auroc = report["stages"]["evaluate_test"]["auroc"]
    if min_auc is not None and auroc < min_auc:
        violations.append(f"test auroc {auroc:.4f} < min_auroc {min_auc:.4f}")
    return violations


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for Milestone 9 scale benchmarks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tier", choices=tuple(TIERS), default="ci")
    parser.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--estimator",
        choices=("logistic", "lightgbm", "xgboost"),
        default="logistic",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Run full cross-validated variance search instead of O(1/N)-scaled fixed variance.",
    )
    parser.add_argument(
        "--variance",
        type=float,
        default=None,
        help="Explicit fixed prior variance (ignored when --tune is set).",
    )
    parser.add_argument("--cox", action="store_true", help="Also benchmark CoxRegression.")
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Emit per-phase preload, fit, and streaming-prediction timings and RAM peaks.",
    )
    parser.add_argument(
        "--max-fold-workers",
        type=int,
        default=None,
        help="Cap concurrent CV fold workers (e.g. 1 to simulate a 64 GB host on a 256 GB server).",
    )
    parser.add_argument("--check-budgets", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    tier = TIERS[args.tier]
    report = run_benchmark(
        tier,
        threads=args.threads,
        seed=args.seed,
        estimator_name=args.estimator,
        tune_variance=args.tune,
        run_cox=args.cox,
        variance=args.variance,
        profile=args.profile,
        max_fold_workers=args.max_fold_workers,
    )
    violations = check_budgets(report) if args.check_budgets else []
    report["budget_violations"] = violations
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"[scale:{tier.name}] wrote {args.out}", flush=True)

    print(json.dumps(report, indent=2), flush=True)
    if violations:
        print(f"[scale:{tier.name}] BUDGET VIOLATIONS: {violations}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
