"""A model followed by a recalibration of its risks: predicting, saving and loading."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import prognos as pg
from prognos._errors import DataError
from prognos._metrics import adjusted_risk
from prognos.covariates import Concepts, Covariates, Demographics, Window

pytest.importorskip("cyclops")
pytestmark = pytest.mark.cyclops

PROBLEM = pg.Problem(target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365))
SMALL = Covariates([Demographics(), Concepts(domain="condition", window=Window(-365, -1))])


@pytest.fixture(scope="module")
def result(eunomia_small_development_seed2: pg.DevelopmentResult) -> pg.DevelopmentResult:
    return eunomia_small_development_seed2


def _risks(model: pg.Model, result: pg.DevelopmentResult) -> np.ndarray:
    rows = result.partition.test
    table = pg.predict(model, result.data, rows=rows).to_arrow()
    return np.asarray(table.column("risk").to_numpy())


def test_adjusted_risk_is_a_line_on_the_logit_scale() -> None:
    risk = np.array([0.0, 0.01, 0.2, 0.5, 0.9, 1.0])
    assert np.allclose(adjusted_risk(risk, 0.0, 1.0)[1:5], risk[1:5], atol=1e-12)
    moved = adjusted_risk(risk, 0.3, 0.8)
    inner = risk[1:5]
    expected = 1 / (1 + np.exp(-(0.3 + 0.8 * np.log(inner / (1 - inner)))))
    assert np.allclose(moved[1:5], expected, atol=1e-12)
    # Risks of exactly 0 and 1 are clipped, so they stay finite and ordered.
    assert 0.0 < moved[0] < moved[1] and moved[4] < moved[5] < 1.0


def test_adjusted_risk_on_the_complementary_log_log_scale() -> None:
    risk = np.array([0.001, 0.05, 0.4, 0.95])
    assert np.allclose(adjusted_risk(risk, 0.0, 1.0, scale="cloglog"), risk, atol=1e-12)
    # An intercept on this scale multiplies the cumulative hazard.
    doubled = adjusted_risk(risk, np.log(2.0), 1.0, scale="cloglog")
    assert np.allclose(doubled, 1 - (1 - risk) ** 2, atol=1e-12)
    assert np.all(np.isfinite(adjusted_risk(risk, 800.0, 1.0, scale="cloglog")))


def test_a_recalibrated_model_adjusts_the_risks_and_nothing_else(
    result: pg.DevelopmentResult,
) -> None:
    model = result.model
    source = result.data.source
    recalibrated = model._recalibrated(method="slope", intercept=0.4, slope=0.7, source=source)

    before = _risks(model, result)
    after = _risks(recalibrated, result)
    assert np.allclose(after, adjusted_risk(before, 0.4, 0.7), atol=1e-15)
    # A positive slope keeps the order of the risks.
    assert np.array_equal(np.argsort(before, kind="stable"), np.argsort(after, kind="stable"))
    # The model it came from is unchanged, and so is everything else about it.
    assert np.array_equal(_risks(model, result), before)
    assert recalibrated.problem == model.problem and recalibrated.covariates == model.covariates
    assert recalibrated.importance.equals(model.importance)
    assert recalibrated.development is model.development
    assert "Recalibrated: on" in str(recalibrated) and "Recalibrated" not in str(model)
    assert "slope 0.7" in str(recalibrated)


def test_recalibrating_twice_is_one_adjustment(result: pg.DevelopmentResult) -> None:
    source = result.data.source
    once = result.model._recalibrated(method="intercept", intercept=0.4, slope=1.0, source=source)
    twice = once._recalibrated(method="slope", intercept=-0.2, slope=0.5, source=source)
    expected = adjusted_risk(adjusted_risk(_risks(result.model, result), 0.4, 1.0), -0.2, 0.5)
    assert np.allclose(_risks(twice, result), expected, atol=1e-12)
    adjustment = twice._adjustment
    assert adjustment is not None
    assert (adjustment.method, adjustment.intercept, adjustment.slope) == ("slope", 0.0, 0.5)
    assert adjustment.original == result.model.provenance.spec_hash
    both = once._recalibrated(method="intercept", intercept=0.1, slope=1.0, source=source)
    assert both._adjustment is not None and both._adjustment.method == "intercept"


def test_a_recalibrated_model_saves_and_loads(result: pg.DevelopmentResult, tmp_path: Path) -> None:
    recalibrated = result.model._recalibrated(
        method="slope", intercept=0.4, slope=0.7, source=result.data.source
    )
    recalibrated.save(tmp_path / "recalibrated", min_cell_count=0)
    result.model.save(tmp_path / "plain", min_cell_count=0)

    saved = json.loads((tmp_path / "recalibrated" / "recalibration.json").read_text())
    assert saved["method"] == "slope" and saved["intercept"] == 0.4 and saved["slope"] == 0.7
    assert saved["original"] == result.model.provenance.spec_hash
    assert saved["source"]["name"] == result.data.source.name
    assert not (tmp_path / "plain" / "recalibration.json").exists()
    # Only a recalibrated model is written in the newer format: a reader that does not
    # know recalibration.json must refuse it, not predict without the adjustment.
    header = json.loads((tmp_path / "recalibrated" / "model.json").read_text())
    assert header["schema"] == "prognos.model/1.1"
    assert json.loads((tmp_path / "plain" / "model.json").read_text())["schema"] == (
        "prognos.model/1.0"
    )

    loaded = pg.Model.load(tmp_path / "recalibrated")
    assert loaded._adjustment == recalibrated._adjustment
    assert np.array_equal(_risks(loaded, result), _risks(recalibrated, result))
    assert pg.Model.load(tmp_path / "plain")._adjustment is None


def test_a_newer_model_format_is_refused(result: pg.DevelopmentResult, tmp_path: Path) -> None:
    result.model.save(tmp_path / "model", min_cell_count=0)
    header_file = tmp_path / "model" / "model.json"
    header = json.loads(header_file.read_text())
    header["schema"] = "prognos.model/1.2"
    header_file.write_text(json.dumps(header))
    with pytest.raises(DataError, match="1\\.2"):
        pg.Model.load(tmp_path / "model")


def test_the_declared_format_must_match_the_recalibration_file(
    result: pg.DevelopmentResult, tmp_path: Path
) -> None:
    # A recalibrated model copied without recalibration.json would otherwise load as the
    # model before recalibration; a plain model with a stray file would be recalibrated.
    recalibrated = result.model._recalibrated(
        method="slope", intercept=0.4, slope=0.7, source=result.data.source
    )
    recalibrated.save(tmp_path / "recalibrated", min_cell_count=0)
    (tmp_path / "recalibrated" / "recalibration.json").unlink()
    with pytest.raises(DataError, match=r"declares prognos\.model/1\.1.*recalibration\.json"):
        pg.Model.load(tmp_path / "recalibrated")

    result.model.save(tmp_path / "plain", min_cell_count=0)
    stray = {"method": "intercept", "intercept": 2.0, "slope": 1.0, "source": None, "original": "x"}
    (tmp_path / "plain" / "recalibration.json").write_text(json.dumps(stray))
    with pytest.raises(DataError, match=r"declares prognos\.model/1\.0.*recalibration\.json"):
        pg.Model.load(tmp_path / "plain")


def test_model_adjustment_property_tracks_binary_recalibration(
    result: pg.DevelopmentResult, tmp_path: Path, no_bootstrap: None
) -> None:
    assert result.model.adjustment is None
    validation = pg.validate(result.model, result.data)
    recal = pg.recalibrate(validation, method="intercept", folds=2, seed=1)
    adj = recal.model.adjustment
    assert adj is not None
    assert adj.method == "intercept" and adj.reference_horizon is None
    recal.model.save(tmp_path / "m")
    loaded = pg.Model.load(tmp_path / "m")
    assert loaded.adjustment == adj


def test_survival_recalibration_preserves_proportional_hazards_and_round_trips(
    cdm: pg.CdmDatabase, tmp_path: Path, no_bootstrap: None
) -> None:
    from prognos._errors import SpecError

    surv_problem = pg.Problem(
        target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 1825)
    )
    cov = Covariates([Demographics(), Concepts(domain="condition", window=Window(-365, -1))])
    surv_data = pg.extract(surv_problem, cdm, covariates=cov)
    part = pg.split(surv_data, seed=3)
    cox_model = pg.fit(pg.CoxRegression(), surv_data, part, seed=3)
    validation = pg.validate(cox_model, surv_data, horizons=[1, 365, 1095, 1825])

    # Binary validation refuses explicit horizon; unknown/bad survival horizon refused.
    bin_val = pg.validate(cox_model, surv_data, horizons=[365])
    with pytest.raises(SpecError, match="not have predictions at this horizon"):
        pg.recalibrate(bin_val, horizon=1095)
    with pytest.raises(SpecError, match="whole number of days"):
        pg.recalibrate(validation, horizon=0)

    recal = pg.recalibrate(validation, method="slope", folds=2, seed=4, horizon=1095)
    adj = recal.model.adjustment
    assert adj is not None and adj.reference_horizon == 1095 and adj.method == "slope"
    before = pg.predict(
        cox_model, surv_data, horizons=[1, 365, 1095, 1825], label="validation"
    ).to_arrow()
    after = pg.predict(
        recal.model, surv_data, horizons=[1, 365, 1095, 1825], label="validation"
    ).to_arrow()
    assert np.all(after.column("risk_1").to_numpy() == 0.0)

    ref_before = before.column("risk_1095").to_numpy()
    for h in (365, 1095, 1825):
        col_before = before.column(f"risk_{h}").to_numpy()
        col_after = after.column(f"risk_{h}").to_numpy()
        expected = adjusted_risk(
            col_before, adj.intercept, adj.slope, scale="cloglog", reference=ref_before
        )
        assert np.allclose(col_after, expected, atol=1e-13)

    # Even with a negative slope, proportional hazards keeps horizon risks non-decreasing.
    neg_slope = cox_model._recalibrated(
        method="slope", intercept=0.2, slope=-0.5, source=None, reference_horizon=1095
    )
    neg_table = pg.predict(
        neg_slope, surv_data, horizons=[1, 365, 1095, 1825], label="validation"
    ).to_arrow()
    stacked = np.column_stack(
        [neg_table.column(f"risk_{h}").to_numpy() for h in (1, 365, 1095, 1825)]
    )
    assert np.all(np.diff(stacked, axis=1) >= -1e-15)

    # Intercept recalibration preserves zero before first event and matches formula.
    recal_int = pg.recalibrate(validation, method="intercept", folds=2, seed=4, horizon=365)
    int_adj = recal_int.model.adjustment
    assert int_adj is not None and int_adj.slope == 1.0 and int_adj.reference_horizon == 365
    after_int = pg.predict(
        recal_int.model, surv_data, horizons=[1, 365, 1095, 1825], label="validation"
    ).to_arrow()
    assert np.all(after_int.column("risk_1").to_numpy() == 0.0)
    assert np.allclose(
        after_int.column("risk_365").to_numpy(),
        adjusted_risk(
            before.column("risk_365").to_numpy(), int_adj.intercept, 1.0, scale="cloglog"
        ),
        atol=1e-13,
    )

    # Save/load round-trip preserves adjustment including reference_horizon.
    recal.model.save(tmp_path / "recal_cox")
    loaded = pg.Model.load(tmp_path / "recal_cox")
    assert loaded.adjustment == adj
    assert (
        pg.predict(loaded, surv_data, horizons=[1, 365, 1095, 1825], label="validation")
        .to_arrow()
        .equals(after)
    )

    # Export and HTML report succeed with survival recalibration.
    validation._with_recalibration(recal).export(tmp_path / "export_cox")
    recal.report(tmp_path / "recal_cox.html")
    assert (tmp_path / "recal_cox.html").is_file()
    assert "complementary log-log" in (tmp_path / "recal_cox.html").read_text()

    # Composition rules: same reference_horizon or slope=1 succeeds; conflicting slopes fail.
    composed_same = recal.model._recalibrated(
        method="slope", intercept=0.1, slope=0.9, source=None, reference_horizon=1095
    )
    assert (
        composed_same.adjustment is not None and composed_same.adjustment.reference_horizon == 1095
    )
    composed_int = recal.model._recalibrated(
        method="intercept", intercept=0.15, slope=1.0, source=None, reference_horizon=365
    )
    assert composed_int.adjustment is not None and composed_int.adjustment.reference_horizon == 1095
    with pytest.raises(SpecError, match="different reference horizons"):
        recal.model._recalibrated(
            method="slope", intercept=0.1, slope=0.9, source=None, reference_horizon=365
        )


def test_binary_recalibration_refuses_horizon(
    result: pg.DevelopmentResult, no_bootstrap: None
) -> None:
    from prognos._errors import SpecError

    val = pg.validate(result.model, result.data)
    with pytest.raises(SpecError, match="got horizon for a binary model"):
        pg.recalibrate(val, horizon=365)


def test_unanchored_slope_composed_with_anchored_intercept_and_persistence_guards(
    cdm: pg.CdmDatabase, tmp_path: Path
) -> None:
    import math

    surv_problem = pg.Problem(
        target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 1825)
    )
    surv_data = pg.extract(surv_problem, cdm, covariates=SMALL)
    part = pg.split(surv_data, seed=3)
    cox = pg.fit(pg.CoxRegression(), surv_data, part, seed=3)

    unanchored = cox._recalibrated(
        method="slope", intercept=0.2, slope=0.5, source=None, reference_horizon=None
    )
    composed = unanchored._recalibrated(
        method="intercept", intercept=0.1, slope=1.0, source=None, reference_horizon=365
    )
    assert composed.adjustment is not None
    assert composed.adjustment.reference_horizon is None
    assert math.isclose(composed.adjustment.slope, 0.5)
    before = pg.predict(cox, surv_data, horizons=[365, 1095], label="validation").to_arrow()
    after = pg.predict(composed, surv_data, horizons=[365, 1095], label="validation").to_arrow()
    for h in (365, 1095):
        step1 = adjusted_risk(
            before.column(f"risk_{h}").to_numpy(), 0.2, 0.5, scale="cloglog", reference=None
        )
        expected = adjusted_risk(step1, 0.1, 1.0, scale="cloglog", reference=None)
        assert np.allclose(after.column(f"risk_{h}").to_numpy(), expected, atol=1e-13)

    # Model.load rejects mismatched outcome_type and invalid recalibration.json.
    bin_recal = cox._recalibrated(
        method="slope", intercept=0.1, slope=0.9, source=None, reference_horizon=365
    )
    recal_dir = tmp_path / "bad_recal"
    bin_recal.save(recal_dir, min_cell_count=0)
    recal_file = recal_dir / "recalibration.json"
    bad_rec = json.loads(recal_file.read_text())
    bad_rec["intercept"] = float("nan")
    recal_file.write_text(json.dumps(bad_rec))
    with pytest.raises(DataError):
        pg.Model.load(recal_dir)

    mismatched_dir = tmp_path / "bad_outcome_type"
    cox.save(mismatched_dir, min_cell_count=0)
    model_file = mismatched_dir / "model.json"
    bad_model = json.loads(model_file.read_text())
    bad_model["outcome_type"] = "binary"
    model_file.write_text(json.dumps(bad_model))
    with pytest.raises(DataError):
        pg.Model.load(mismatched_dir)
