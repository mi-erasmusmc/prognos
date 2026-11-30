from __future__ import annotations

import datetime

import pyarrow as pa
import pytest

from prognos._errors import DataError
from prognos._model import Predictions


def _table(**overrides: pa.Array) -> pa.Table:
    columns: dict[str, pa.Array] = {
        "row_id": pa.array([0, 1, 2], pa.int64()),
        "person_id": pa.array([10, 11, 11], pa.int64()),
        "index_date": pa.array([datetime.date(2020, 1, 1)] * 3, pa.date32()),
        "outcome": pa.array([True, False, False]),
        "days_at_risk": pa.array([20, 365, 365], pa.int32()),
        "age": pa.array([40, 61, 61], pa.int16()),
        "sex": pa.array(["female", "male", "male"]).dictionary_encode(),
        "risk": pa.array([0.3, 0.1, 0.2]),
    }
    columns.update(overrides)
    return pa.table(columns)


def test_create_holds_the_table_and_its_description() -> None:
    table = _table()
    predictions = Predictions._create(table, outcome_type="binary", horizons=[365], label="test")
    assert predictions.to_arrow().equals(table)
    assert predictions.outcome_type == "binary"
    assert list(predictions.horizons) == [365]
    assert predictions.label == "test"
    assert predictions.has_outcomes
    assert predictions.attrition is None


def test_missing_column_is_a_data_error() -> None:
    table = _table().drop_columns(["person_id"])
    with pytest.raises(DataError, match="person_id"):
        Predictions._create(table, outcome_type="binary", horizons=[365], label="test")


@pytest.mark.parametrize("bad", [1.5, -0.1, float("nan"), None])
def test_risk_outside_zero_to_one_is_a_data_error(bad: float | None) -> None:
    table = _table(risk=pa.array([0.3, bad, 0.2], pa.float64()))
    with pytest.raises(DataError, match="outside 0 to 1"):
        Predictions._create(table, outcome_type="binary", horizons=[365], label="test")


def test_risks_of_exactly_zero_and_one_are_accepted() -> None:
    table = _table(risk=pa.array([0.0, 1.0, 0.5]))
    Predictions._create(table, outcome_type="binary", horizons=[365], label="test")


def test_integer_outcome_is_stored_as_boolean() -> None:
    table = _table(outcome=pa.array([1, 0, 0], pa.int8()))
    predictions = Predictions._create(table, outcome_type="binary", horizons=[365], label="cv")
    assert predictions.to_arrow()["outcome"].to_pylist() == [True, False, False]


def test_outcome_other_than_zero_or_one_is_a_data_error() -> None:
    table = _table(outcome=pa.array([2, 0, 0], pa.int8()))
    with pytest.raises(DataError, match="not 0 or 1"):
        Predictions._create(table, outcome_type="binary", horizons=[365], label="test")


def test_missing_outcome_for_known_rows_is_a_data_error() -> None:
    table = _table(outcome=pa.array([True, None, False]))
    with pytest.raises(DataError, match="missing outcomes"):
        Predictions._create(table, outcome_type="binary", horizons=[365], label="test")


def test_new_people_have_no_outcomes() -> None:
    table = _table(outcome=pa.nulls(3, pa.bool_()), days_at_risk=pa.nulls(3, pa.int32()))
    predictions = Predictions._create(table, outcome_type="binary", horizons=[365], label="new")
    assert not predictions.has_outcomes


@pytest.mark.parametrize("horizons", [[], [0], [365, 730], [730, 365]])
def test_invalid_binary_horizons_are_a_data_error(horizons: list[int]) -> None:
    with pytest.raises(DataError, match="horizons"):
        Predictions._create(_table(), outcome_type="binary", horizons=horizons, label="test")


def test_survival_predictions_need_one_risk_column_per_horizon() -> None:
    table = _table().drop_columns(["risk"]).append_column("risk_365", pa.array([0.3, 0.1, 0.2]))
    with pytest.raises(DataError, match="risk_730"):
        Predictions._create(table, outcome_type="survival", horizons=[365, 730], label="test")
    table = table.append_column("risk_730", pa.array([0.4, 0.2, 0.3]))
    predictions = Predictions._create(
        table, outcome_type="survival", horizons=[365, 730], label="test"
    )
    assert list(predictions.horizons) == [365, 730]
