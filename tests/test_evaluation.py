from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
import pyarrow as pa
import pytest
from numpy.typing import NDArray

import prognos as pg
from prognos._errors import DataError, SpecError
from prognos._evaluation import evaluate
from prognos._metrics import BINARY_METRICS, CURVE_GRID, SMOOTHED_METRICS
from prognos._model import Predictions
from prognos.covariates import Covariates, Demographics
from prognos.extend import Metric, OutcomeType


def _predictions(
    n: int = 600,
    *,
    seed: int = 0,
    label: str = "test",
    persons: NDArray[np.int64] | None = None,
    risk: NDArray[np.float64] | None = None,
    outcome: NDArray[np.bool_] | None = None,
) -> Predictions:
    rng = np.random.default_rng(seed)
    if risk is None:
        risk = rng.beta(1.0, 4.0, n)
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
    return Predictions._create(table, outcome_type="binary", horizons=[365], label=label)  # type: ignore[arg-type]


def test_evaluate_reports_counts_and_the_binary_battery() -> None:
    predictions = _predictions()
    evaluation = evaluate(predictions, bootstrap_samples=50)
    outcome = predictions.to_arrow()["outcome"].to_numpy(zero_copy_only=False)
    assert evaluation.outcome_type == "binary"
    assert evaluation.label == "test"
    assert evaluation.n == 600
    assert evaluation.n_outcomes == int(outcome.sum())
    for name in BINARY_METRICS:
        value = evaluation.metric(name)
        assert value.value is not None
        assert value.lower is not None and value.upper is not None
        assert value.lower <= value.upper


def test_metrics_table_has_one_row_per_metric_and_subgroup() -> None:
    evaluation = evaluate(_predictions(), bootstrap_samples=0, subgroups=("sex",))
    table = evaluation.metrics
    assert table.column_names == [
        "metric",
        "value",
        "lower",
        "upper",
        "horizon",
        "subgroup",
        "reason",
    ]
    # The smoothed calibration metrics are reported for everyone only.
    assert table.num_rows == 3 * len(BINARY_METRICS) + len(SMOOTHED_METRICS)
    assert set(table["subgroup"].to_pylist()) == {None, "sex=female", "sex=male"}


def test_zero_bootstrap_samples_turns_intervals_off() -> None:
    evaluation = evaluate(_predictions(), bootstrap_samples=0)
    auroc = evaluation.metric("auroc")
    assert auroc.value is not None
    assert auroc.lower is None and auroc.upper is None


def test_one_class_is_missing_with_a_reason_not_an_error() -> None:
    predictions = _predictions(outcome=np.zeros(600, dtype=bool))
    evaluation = evaluate(predictions, bootstrap_samples=20)
    auroc = evaluation.metric("auroc")
    assert auroc.value is None and auroc.lower is None
    assert auroc.reason is not None and "outcome" in auroc.reason
    assert evaluation.metric("brier").value is not None


def test_constant_risks_are_evaluated() -> None:
    evaluation = evaluate(_predictions(risk=np.full(600, 0.2)), bootstrap_samples=20)
    assert evaluation.metric("auroc").value is None
    assert evaluation.metric("calibration_in_the_large").value is not None


def test_new_people_cannot_be_evaluated() -> None:
    n = 3
    table = pa.table(
        {
            "row_id": pa.array(range(n), pa.int64()),
            "person_id": pa.array(range(n), pa.int64()),
            "index_date": pa.array(np.zeros(n, dtype="datetime64[D]"), pa.date32()),
            "outcome": pa.nulls(n, pa.bool_()),
            "days_at_risk": pa.nulls(n, pa.int32()),
            "age": pa.array([50] * n, pa.int16()),
            "sex": pa.array(["male"] * n),
            "risk": pa.array([0.1, 0.2, 0.3]),
        }
    )
    predictions = Predictions._create(table, outcome_type="binary", horizons=[365], label="new")
    with pytest.raises(DataError, match="new people"):
        evaluate(predictions)


def test_survival_predictions_are_evaluated() -> None:
    n = 4
    table = pa.table(
        {
            "row_id": pa.array(range(n), pa.int64()),
            "person_id": pa.array(range(n), pa.int64()),
            "index_date": pa.array(np.zeros(n, dtype="datetime64[D]"), pa.date32()),
            "outcome": pa.array([True, False, False, True]),
            "days_at_risk": pa.array([5, 365, 365, 9], pa.int32()),
            "age": pa.array([50] * n, pa.int16()),
            "sex": pa.array(["male"] * n),
            "risk_365": pa.array([0.1, 0.2, 0.3, 0.4]),
        }
    )
    predictions = Predictions._create(table, outcome_type="survival", horizons=[365], label="test")
    evaluation = evaluate(predictions, bootstrap_samples=0)
    assert evaluation.outcome_type == "survival"
    # By hand: the outcome on day 5 (risk 0.1) is compared with the three entries
    # followed longer, all of higher risk; the one on day 9 (risk 0.4) with the two
    # followed to day 365, both of lower risk. 2 concordant pairs out of 5.
    assert evaluation.metric("c_index").value == pytest.approx(0.4, abs=1e-12)


def test_intervals_are_reproducible_for_a_seed_and_change_with_it() -> None:
    predictions = _predictions()
    first = evaluate(predictions, bootstrap_samples=100, seed=1).metric("auroc")
    again = evaluate(predictions, bootstrap_samples=100, seed=1).metric("auroc")
    other = evaluate(predictions, bootstrap_samples=100, seed=2).metric("auroc")
    assert (first.lower, first.upper) == (again.lower, again.upper)
    assert (first.lower, first.upper) != (other.lower, other.upper)
    assert first.value == other.value


def test_bootstrap_resamples_people_not_rows() -> None:
    # Every person appears twice with identical rows. If people are resampled, both
    # rows always travel together, which is the same as resampling the single rows of
    # the deduplicated data with weight 2: every interval is identical. Resampling
    # rows would split the pairs and give different intervals.
    n = 300
    rng = np.random.default_rng(4)
    risk = rng.beta(1.0, 4.0, n)
    outcome = rng.random(n) < risk
    single = _predictions(n, risk=risk, outcome=outcome)
    doubled = _predictions(
        2 * n,
        risk=np.repeat(risk, 2),
        outcome=np.repeat(outcome, 2),
        persons=np.repeat(np.arange(n), 2),
    )
    a = evaluate(single, bootstrap_samples=200, seed=3, subgroups=())
    b = evaluate(doubled, bootstrap_samples=200, seed=3, subgroups=())
    for name in BINARY_METRICS:
        left, right = a.metric(name), b.metric(name)
        assert left.lower == pytest.approx(right.lower, abs=1e-9), name
        assert left.upper == pytest.approx(right.upper, abs=1e-9), name


def test_subgroups_report_each_recorded_value() -> None:
    evaluation = evaluate(_predictions(), bootstrap_samples=0)
    groups = {s for s in evaluation.metrics["subgroup"].to_pylist() if s is not None}
    assert {"sex=female", "sex=male"} <= groups
    assert {"age_group=30-39", "age_group=70-79"} <= groups
    assert evaluation.metric("auroc", subgroup="sex=female").value is not None
    with pytest.raises(SpecError, match="sex=female"):
        evaluation.metric("auroc", subgroup="sex=other")


def test_race_is_skipped_where_it_is_not_recorded() -> None:
    evaluation = evaluate(_predictions(), bootstrap_samples=0, subgroups=("race",))
    assert set(evaluation.metrics["subgroup"].to_pylist()) == {None}


def test_an_unknown_metric_is_a_spec_error_that_lists_the_metrics() -> None:
    evaluation = evaluate(_predictions(), bootstrap_samples=0)
    with pytest.raises(SpecError, match="c_index") as raised:
        evaluation.metric("c_index")
    assert "auroc" in str(raised.value) and "brier" in str(raised.value)
    assert not isinstance(raised.value, KeyError)


def test_calibration_table_has_the_documented_columns() -> None:
    evaluation = evaluate(_predictions(), bootstrap_samples=0)
    table = evaluation.calibration
    assert table.column_names == [
        "horizon",
        "risk_group",
        "min_risk",
        "max_risk",
        "n",
        "n_outcomes",
        "n_censored",
        "mean_risk",
        "observed_risk",
        "lower",
        "upper",
    ]
    assert table.num_rows == 10
    assert sum(table["n"].to_pylist()) == 600
    assert table["horizon"].null_count == 10


def test_threshold_table_has_the_fixed_grid() -> None:
    table = evaluate(_predictions(), bootstrap_samples=0).thresholds
    assert table.num_rows == 99
    assert table["threshold"].to_pylist()[:2] == [0.01, 0.02]
    assert "net_benefit" in table.column_names


@dataclass(frozen=True)
class MeanRisk(Metric):
    name: ClassVar[str] = "mean_risk"
    outcome_type: ClassVar[OutcomeType] = "binary"

    def compute(
        self,
        risk: NDArray[np.float64],
        outcome: NDArray[np.bool_],
        days_at_risk: NDArray[np.int64],
        *,
        horizon: int | None = None,
    ) -> float:
        return float(risk.mean())


@dataclass(frozen=True)
class Undefined(Metric):
    name: ClassVar[str] = "undefined"
    outcome_type: ClassVar[OutcomeType] = "binary"

    def compute(
        self,
        risk: NDArray[np.float64],
        outcome: NDArray[np.bool_],
        days_at_risk: NDArray[np.int64],
        *,
        horizon: int | None = None,
    ) -> float:
        raise DataError("Never defined.")


@dataclass(frozen=True)
class SurvivalOnly(MeanRisk):
    name: ClassVar[str] = "survival_only"
    outcome_type: ClassVar[OutcomeType] = "survival"


def test_extra_metrics_are_computed_with_intervals() -> None:
    predictions = _predictions()
    evaluation = evaluate(
        predictions,
        bootstrap_samples=30,
        extra_metrics=(MeanRisk(), Undefined(), SurvivalOnly()),
        subgroups=(),
    )
    risk = predictions.to_arrow()["risk"].to_numpy()
    mean_risk = evaluation.metric("mean_risk")
    assert mean_risk.value == pytest.approx(risk.mean())
    assert mean_risk.lower is not None and mean_risk.lower < mean_risk.value
    undefined = evaluation.metric("undefined")
    assert undefined.value is None and undefined.reason == "Never defined."
    survival = evaluation.metric("survival_only")
    assert survival.value is None and survival.reason is not None


def test_extra_metric_with_a_taken_name_is_a_spec_error() -> None:
    @dataclass(frozen=True)
    class Auroc(MeanRisk):
        name: ClassVar[str] = "auroc"

    with pytest.raises(SpecError, match="auroc"):
        evaluate(_predictions(), extra_metrics=(Auroc(),))


@pytest.mark.parametrize(
    "arguments",
    [{"confidence_level": 1.0}, {"bootstrap_samples": -1}, {"subgroups": ("height",)}],
)
def test_invalid_arguments_are_spec_errors(arguments: dict[str, object]) -> None:
    with pytest.raises(SpecError):
        evaluate(_predictions(), **arguments)  # type: ignore[arg-type]


def test_text_and_html_show_the_main_metrics() -> None:
    evaluation = evaluate(_predictions(), bootstrap_samples=20)
    text = str(evaluation)
    assert "auroc" in text and "95% CI" in text and "600 entries" in text
    html = evaluation._repr_html_()
    assert "<table>" in html and "calibration_slope" in html


def test_smoothed_calibration_metrics_have_intervals() -> None:
    evaluation = evaluate(_predictions(), bootstrap_samples=50)
    for name in SMOOTHED_METRICS:
        value = evaluation.metric(name)
        assert value.value is not None and value.value >= 0
        assert value.lower is not None and value.upper is not None
    assert evaluation.metric("e50").value <= evaluation.metric("e90").value  # type: ignore[operator]


def test_calibration_curve_is_on_the_fixed_grid_inside_the_risk_range() -> None:
    predictions = _predictions(risk=np.random.default_rng(1).uniform(0.1, 0.5, 600))
    curve = evaluate(predictions, bootstrap_samples=30).calibration_curve
    assert curve.column_names == ["horizon", "risk", "observed_risk", "lower", "upper", "n"]
    assert curve["risk"].to_pylist() == CURVE_GRID.tolist()
    observed = curve["observed_risk"].to_pylist()
    risks = curve["risk"].to_pylist()
    # The curve is given where a predicted risk lies within half a grid step.
    assert all(
        (o is None) == (r < 0.095 or r > 0.505) for o, r in zip(observed, risks, strict=True)
    )
    assert curve["lower"].null_count == curve["observed_risk"].null_count
    # The support counts the entries within half a grid step; the curve is given where
    # it is at least one.
    risk = predictions.to_arrow()["risk"].to_numpy()
    support = curve["n"].to_pylist()
    for r, n in zip(risks, support, strict=True):
        assert n == int(np.sum(np.abs(risk - r) <= 0.005 + 1e-12))
    assert all((o is None) == (n == 0) for o, n in zip(observed, support, strict=True))


def test_constant_risks_leave_the_smoothed_metrics_missing() -> None:
    evaluation = evaluate(_predictions(risk=np.full(600, 0.2)), bootstrap_samples=0)
    ici = evaluation.metric("ici")
    assert ici.value is None and ici.reason is not None and "three distinct" in ici.reason


def test_subgroup_sizes_count_the_rows_of_each_subgroup() -> None:
    predictions = _predictions()
    table = predictions.to_arrow()
    evaluation = evaluate(predictions, bootstrap_samples=0, subgroups=("sex", "age_group"))
    sizes = evaluation.subgroups
    assert sizes.column_names == ["subgroup", "n", "n_outcomes"]
    assert sizes.schema.field("n").type == pa.int64()
    expected: dict[str, tuple[int, int]] = {}
    for row in table.to_pylist():
        lo = row["age"] // 10 * 10
        for name in (f"sex={row['sex']}", f"age_group={lo}-{lo + 9}"):
            n, e = expected.get(name, (0, 0))
            expected[name] = (n + 1, e + int(row["outcome"]))
    got = {r["subgroup"]: (r["n"], r["n_outcomes"]) for r in sizes.to_pylist()}
    assert got == expected
    # One row per subgroup the metrics were computed for, in the same names.
    named = {s for s in evaluation.metrics.column("subgroup").to_pylist() if s is not None}
    assert set(got) == named


def test_no_subgroups_give_an_empty_size_table() -> None:
    evaluation = evaluate(_predictions(), bootstrap_samples=0, subgroups=())
    assert evaluation.subgroups.num_rows == 0
    assert evaluation.subgroups.column_names == ["subgroup", "n", "n_outcomes"]


def test_confidence_level_and_bootstrap_samples_are_recorded() -> None:
    evaluation = evaluate(_predictions(), confidence_level=0.9, bootstrap_samples=7)
    assert evaluation.confidence_level == 0.9
    assert evaluation.bootstrap_samples == 7
    assert "90% CI" in str(evaluation)


@pytest.mark.parametrize(
    ("outcome", "shown"),
    [
        ([True, False, False], "fewer than 5 entries, suppressed"),
        ([True] * 3 + [False] * 37, "40 entries, suppressed"),
        ([True] * 37 + [False] * 3, "40 entries, suppressed"),
        ([True] * 10 + [False] * 30, "40 entries, 10 with the outcome"),
        ([False] * 40, "40 entries, 0 with the outcome"),
    ],
)
def test_a_printed_evaluation_shows_no_count_from_1_to_4(outcome: list[bool], shown: str) -> None:
    n = len(outcome)
    evaluation = evaluate(
        _predictions(n, risk=np.full(n, 0.2), outcome=np.array(outcome)),
        bootstrap_samples=0,
        subgroups=(),
    )
    text, html = str(evaluation), evaluation._repr_html_()
    assert shown in text and shown in html
    heading = text.splitlines()[0]
    assert not any(f" {k} " in heading for k in range(1, 5)), heading


def test_a_printed_evaluation_with_suppressed_outcomes_shows_no_metric() -> None:
    # Found by the milestone 3 review: the heading said "suppressed" and the metrics
    # under it gave the count back (calibration-in-the-large with the observed / expected
    # ratio, or the Brier score with the scaled Brier score, give the outcome rate).
    rng = np.random.default_rng(4)
    risk = rng.uniform(0.05, 0.4, 60)
    outcome = np.zeros(60, dtype=bool)
    outcome[:3] = True
    evaluation = evaluate(_predictions(60, risk=risk, outcome=outcome), bootstrap_samples=0)
    value = re.compile(r"-?\d+\.\d{3}")
    for text in (str(evaluation), evaluation._repr_html_()):
        assert "calibration_in_the_large" in text and "suppressed" in text
        assert not value.search(text), text
    # A repr ends up in logs and tracebacks: no counts.
    assert repr(evaluation) == "Evaluation(label='test', outcome_type='binary')"
    assert value.search(str(evaluate(_predictions(), bootstrap_samples=0)))


def test_predict_retains_race_and_ethnicity_and_evaluate_reports_them(eunomia_file: Path) -> None:
    problem = pg.Problem(
        target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365)
    )
    covariates = Covariates([Demographics(age="years", name="demo")])
    with pg.eunomia() as cdm:
        data = pg.extract(problem, cdm, covariates=covariates)

    pop = data.population
    replacements = {
        "race": ["White" if i % 2 == 0 else "Black" for i in range(pop.num_rows)],
        "ethnicity": ["Hispanic" if i % 2 == 0 else "Not Hispanic" for i in range(pop.num_rows)],
    }
    patched_pop = pop
    for name, values in replacements.items():
        idx = patched_pop.schema.get_field_index(name)
        field = patched_pop.schema.field(name)
        raw = pa.array(values, type=pa.string())
        col = (
            raw.dictionary_encode().cast(field.type)
            if pa.types.is_dictionary(field.type)
            else raw.cast(field.type)
        )
        patched_pop = patched_pop.set_column(idx, field, col)

    patched_data = pg.PredictionData._create(
        problem=data.problem,
        covariates=data.covariates,
        population=patched_pop,
        attrition=data.attrition,
        covariate_data=data.covariate_data,
        source=data.source,
        provenance=data.provenance,
    )
    model = pg.Model.from_coefficients(
        problem,
        covariates,
        coefficients={("demo", "age"): 0.03, ("demo", "female"): -0.2},
    )
    preds = pg.predict(model, patched_data)
    table = preds.to_arrow()
    assert "race" in table.column_names
    assert "ethnicity" in table.column_names
    assert set(table.column("race").to_pylist()) == {"White", "Black"}
    assert set(table.column("ethnicity").to_pylist()) == {"Hispanic", "Not Hispanic"}

    ev = evaluate(
        preds,
        subgroups=("sex", "age_group", "race", "ethnicity"),
        bootstrap_samples=0,
    )
    expected_subgroups = {
        "race=White",
        "race=Black",
        "ethnicity=Hispanic",
        "ethnicity=Not Hispanic",
    }
    assert expected_subgroups <= set(ev.subgroups.column("subgroup").to_pylist())
    metric_subgroups = {s for s in ev.metrics.column("subgroup").to_pylist() if s is not None}
    assert expected_subgroups <= metric_subgroups


def test_extra_metrics_rejects_non_metric_instances() -> None:
    predictions = _predictions()
    for bad in (("not_a_metric",), [object()]):
        with pytest.raises(SpecError):
            evaluate(predictions, extra_metrics=bad, bootstrap_samples=0)  # type: ignore[arg-type]


def test_threaded_bootstrap_matches_serial_bit_for_bit(monkeypatch: pytest.MonkeyPatch) -> None:
    import prognos._evaluation as eval_module

    predictions = _predictions(n=600, seed=11)
    monkeypatch.setattr(eval_module, "_bootstrap_workers", lambda _n, _b: 1)
    serial = evaluate(predictions, bootstrap_samples=40, seed=7)
    monkeypatch.setattr(eval_module, "_bootstrap_workers", lambda _n, _b: 4)
    parallel = evaluate(predictions, bootstrap_samples=40, seed=7)
    assert parallel.metrics.equals(serial.metrics)
    assert parallel.calibration_curve.equals(serial.calibration_curve)
