"""Scale benchmark smoke test exercising the disk-backed Milestone 9 harness."""

from __future__ import annotations

import pytest
from tools.scale_benchmark import TIERS, check_budgets, run_benchmark


@pytest.mark.slow
@pytest.mark.cyclops
def test_scale_smoke_tier_within_budget() -> None:
    report = run_benchmark(
        TIERS["smoke"],
        threads=2,
        seed=42,
        estimator_name="logistic",
        tune_variance=False,
        run_cox=True,
    )
    assert check_budgets(report) == []
    assert report["stages"]["evaluate_test"]["auroc"] >= 0.72
    assert report["stages"]["cox"]["c_index"] >= 0.70
