"""ConceptCounts, MeasurementValues, CohortPresence and covariate identity on hand-built CDMs.

Every table is built here in an in-memory DuckDB. Person ``i`` has cohort row ``i`` and
the index date ``BASE``; days in the records are offsets from it.
"""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, ClassVar

import duckdb
import pyarrow as pa
import pytest

import prognos as pg
from prognos._db.connection import DuckDBAdapter
from prognos._db.covariates import (
    RANGE_GROUPS,
    analysis_identity,
    covariate_id,
    run_analyses,
)
from prognos._errors import SpecError
from prognos.covariates import (
    CohortPresence,
    ConceptCounts,
    Concepts,
    CovariateAnalysis,
    Covariates,
    Demographics,
    Domain,
    Events,
    MeasurementValues,
    RiskScore,
    Window,
)
from prognos.extend import ExtractionContext

BASE = date(2015, 6, 1)
CONTEXT = ExtractionContext(
    dialect="duckdb", cdm_schema="main", cohort_table="cohort_rows", generated_cohorts="cohort"
)
WINDOW = Window(-30, -1)

# Concepts: 11 is an ancestor of 12; 13 stands alone. 21 and 22 are measurements,
# 8840 and 8713 units.
CONCEPTS = {
    11: "Asthma",
    12: "Severe asthma",
    13: "Gout",
    21: "Hemoglobin",
    22: "Creatinine",
    8840: "mg/dL",
    8713: "g/dL",
}
ANCESTORS = [(11, 11), (11, 12), (12, 12), (13, 13), (21, 21), (22, 22)]


def day(offset: int) -> date:
    return BASE + timedelta(days=offset)


@dataclass
class Measurement:
    person: int
    concept: int
    offset: int
    value: float | None
    unit: int | None = 8840
    low: float | None = None
    high: float | None = None


def build_cdm(
    n_persons: int,
    *,
    eras: Sequence[tuple[int, int, int, int]] = (),
    records: Sequence[tuple[str, int, int, int]] = (),
    visits: Sequence[tuple[int, int, int, int | None]] = (),
    measurements: Sequence[Measurement] = (),
    cohorts: Sequence[tuple[int, int, int, int]] = (),
) -> DuckDBAdapter:
    """Build the CDM tables.

    Args:
        eras: (person, concept, start offset, end offset) in both condition_era and
            drug_era.
        records: (domain, person, concept, offset) for procedure, measurement,
            observation and device records with a single date.
        visits: (person, visit concept, start offset, end offset or None).
        measurements: Measurement rows with values.
        cohorts: (cohort id, person, start offset, end offset) in the cohort table.
    """
    connection = duckdb.connect()

    def table(name: str, columns: dict[str, pa.Array]) -> None:
        connection.register(f"{name}_src", pa.table(columns))
        connection.execute(f"CREATE TABLE {name} AS SELECT * FROM {name}_src")
        connection.unregister(f"{name}_src")

    def ints(values: Sequence[int | None]) -> pa.Array:
        return pa.array(values, pa.int64())

    def dates(offsets: Sequence[int | None]) -> pa.Array:
        return pa.array([None if o is None else day(o) for o in offsets], pa.date32())

    table(
        "cohort_rows",
        {
            "row_id": ints(range(n_persons)),
            "person_id": ints(range(n_persons)),
            "index_date": dates([0] * n_persons),
        },
    )
    for prefix in ("condition", "drug"):
        table(
            f"{prefix}_era",
            {
                "person_id": ints([e[0] for e in eras]),
                f"{prefix}_concept_id": ints([e[1] for e in eras]),
                f"{prefix}_era_start_date": dates([e[2] for e in eras]),
                f"{prefix}_era_end_date": dates([e[3] for e in eras]),
            },
        )
    for domain, name, date_column in (
        ("procedure", "procedure_occurrence", "procedure_date"),
        ("observation", "observation", "observation_date"),
    ):
        rows = [r for r in records if r[0] == domain]
        table(
            name,
            {
                "person_id": ints([r[1] for r in rows]),
                f"{domain}_concept_id": ints([r[2] for r in rows]),
                date_column: dates([r[3] for r in rows]),
            },
        )
    devices = [r for r in records if r[0] == "device"]
    table(
        "device_exposure",
        {
            "person_id": ints([r[1] for r in devices]),
            "device_concept_id": ints([r[2] for r in devices]),
            "device_exposure_start_date": dates([r[3] for r in devices]),
            "device_exposure_end_date": dates([None for _ in devices]),
        },
    )
    rows = [
        Measurement(r[1], r[2], r[3], None, None) for r in records if r[0] == "measurement"
    ] + list(measurements)
    table(
        "measurement",
        {
            "person_id": ints([m.person for m in rows]),
            "measurement_concept_id": ints([m.concept for m in rows]),
            "measurement_date": dates([m.offset for m in rows]),
            "value_as_number": pa.array([m.value for m in rows], pa.float64()),
            "unit_concept_id": ints([m.unit for m in rows]),
            "range_low": pa.array([m.low for m in rows], pa.float64()),
            "range_high": pa.array([m.high for m in rows], pa.float64()),
        },
    )
    table(
        "visit_occurrence",
        {
            "person_id": ints([v[0] for v in visits]),
            "visit_concept_id": ints([v[1] for v in visits]),
            "visit_start_date": dates([v[2] for v in visits]),
            "visit_end_date": dates([v[3] for v in visits]),
        },
    )
    table(
        "cohort",
        {
            "cohort_definition_id": ints([c[0] for c in cohorts]),
            "subject_id": ints([c[1] for c in cohorts]),
            "cohort_start_date": dates([c[2] for c in cohorts]),
            "cohort_end_date": dates([c[3] for c in cohorts]),
        },
    )
    table(
        "concept",
        {
            "concept_id": ints(list(CONCEPTS)),
            "concept_name": pa.array(list(CONCEPTS.values()), pa.string()),
        },
    )
    table(
        "concept_ancestor",
        {
            "ancestor_concept_id": ints([a for a, _ in ANCESTORS]),
            "descendant_concept_id": ints([d for _, d in ANCESTORS]),
        },
    )
    return DuckDBAdapter(connection)


def by_row(
    adapter: DuckDBAdapter,
    analysis: CovariateAnalysis,
    *,
    exclude_concepts: Sequence[int] = (),
    exclude_descendants: bool = True,
) -> dict[int, dict[str, float]]:
    """Run one analysis and return {row: {covariate name: value}}, names without the label."""
    data, reference = run_analyses(
        adapter,
        [analysis],
        CONTEXT,
        exclude_concepts=exclude_concepts,
        exclude_descendants=exclude_descendants,
    )
    names = {row["covariate_id"]: row["name"].split(": ", 1)[1] for row in reference.to_pylist()}
    result: dict[int, dict[str, float]] = {}
    for row in data.to_pylist():
        result.setdefault(row["row_id"], {})[names[row["covariate_id"]]] = row["value"]
    return result


def raw(adapter: DuckDBAdapter, analysis: CovariateAnalysis) -> list[dict[str, Any]]:
    """Return the rows of the analysis' own query, sorted."""
    rows = adapter.fetch_arrow(analysis.build_sql(CONTEXT)).to_pylist()
    return sorted(rows, key=lambda r: tuple(str(v) for v in r.values()))


# ConceptCounts


def test_concept_counts_count_distinct_condition_concepts_whose_eras_overlap_the_window() -> None:
    adapter = build_cdm(
        3,
        eras=[
            (0, 11, -40, -30),  # ends on the window's first day: counts
            (0, 11, -5, -2),  # the same concept again: counted once
            (0, 12, -1, 10),  # starts on the window's last day: counts
            (0, 13, -60, -31),  # ends the day before the window: no
            (0, 13, 0, 5),  # starts on the index date, after the window: no
            (1, 13, -400, 400),  # spans the whole window: counts
            (1, 0, -10, -5),  # concept 0 is never counted
        ],
    )
    analysis = ConceptCounts(domain="condition", window=WINDOW)
    assert by_row(adapter, analysis) == {
        0: {"distinct condition concepts": 2.0},
        1: {"distinct condition concepts": 1.0},
    }


def test_a_person_without_records_has_no_count_row_and_absence_means_zero() -> None:
    adapter = build_cdm(2, eras=[(0, 11, -3, -3)])
    data, reference = run_analyses(adapter, [ConceptCounts(domain="drug", window=WINDOW)], CONTEXT)
    assert data.column("row_id").to_pylist() == [0]
    row = reference.to_pylist()[0]
    assert row["concept_id"] == 0
    assert row["is_binary"] is False
    assert row["missing_means_zero"] is True
    assert row["name"] == "drug count (days -30 to -1): distinct drug ingredients"


@pytest.mark.parametrize("domain", ["procedure", "measurement", "observation", "device"])
def test_concept_counts_of_single_date_domains_include_both_window_ends(domain: Domain) -> None:
    records = [
        (domain, 0, 11, -30),
        (domain, 0, 12, -1),
        (domain, 0, 12, -2),
        (domain, 0, 13, -31),
        (domain, 0, 13, 0),
        (domain, 1, 13, -31),
    ]
    adapter = build_cdm(2, records=records)
    analysis = ConceptCounts(domain=domain, window=WINDOW)
    assert by_row(adapter, analysis) == {0: {f"distinct {domain} concepts": 2.0}}


def test_visit_counts_count_visits_not_concepts() -> None:
    adapter = build_cdm(
        2,
        visits=[
            (0, 9201, -10, -8),
            (0, 9201, -5, -5),
            (0, 9202, -40, -30),  # ends on the window's first day
            (0, 9202, -3, None),  # no end date: its start date counts
            (0, 9202, -40, -31),
            (1, 0, -3, -3),  # concept 0 is never counted
        ],
    )
    assert by_row(adapter, ConceptCounts(domain="visit", window=WINDOW)) == {0: {"visits": 4.0}}


def test_concept_counts_do_not_count_excluded_concepts_or_their_descendants() -> None:
    adapter = build_cdm(1, eras=[(0, 11, -3, -3), (0, 12, -3, -3), (0, 13, -3, -3)])
    analysis = ConceptCounts(domain="condition", window=WINDOW)
    name = "distinct condition concepts"
    assert by_row(adapter, analysis) == {0: {name: 3.0}}
    assert by_row(adapter, analysis, exclude_concepts=[11]) == {0: {name: 1.0}}
    assert by_row(adapter, analysis, exclude_concepts=[11], exclude_descendants=False) == {
        0: {name: 2.0}
    }
    assert by_row(adapter, analysis, exclude_concepts=[11, 13]) == {}


def test_concept_counts_with_all_history() -> None:
    adapter = build_cdm(1, eras=[(0, 11, -5000, -4000), (0, 13, -3, -3)])
    analysis = ConceptCounts(domain="condition", window=Window(None, -1))
    assert by_row(adapter, analysis) == {0: {"distinct condition concepts": 2.0}}


# MeasurementValues


def several_values() -> list[Measurement]:
    return [
        Measurement(0, 21, -30, 10.0),  # first day of the window
        Measurement(0, 21, -20, 14.0),
        Measurement(0, 21, -1, 13.0),  # last day of the window, twice
        Measurement(0, 21, -1, 12.0),
        Measurement(0, 21, -31, 1.0),  # before the window
        Measurement(0, 21, 0, 99.0),  # the index date, after the window
        Measurement(0, 21, -5, None),  # no value
        Measurement(0, 0, -5, 50.0),  # no concept
    ]


@pytest.mark.parametrize(
    ("aggregate", "expected"),
    [("last", 12.0), ("min", 10.0), ("max", 14.0), ("mean", 12.25)],
)
def test_measurement_values_aggregate_the_values_in_the_window(
    aggregate: str, expected: float
) -> None:
    adapter = build_cdm(2, measurements=several_values())
    analysis = MeasurementValues(window=WINDOW, aggregate=aggregate)  # type: ignore[arg-type]
    assert by_row(adapter, analysis) == {0: {"Hemoglobin (mg/dL)": expected}}


def test_last_takes_the_lower_of_two_values_on_the_same_day_in_any_row_order() -> None:
    values = [Measurement(0, 21, -2, v) for v in (7.5, 3.25, 5.0)] + [Measurement(0, 21, -9, 1.0)]
    adapter = build_cdm(1)
    connection = adapter._connection
    for order in itertools.permutations(values):
        connection.register(
            "m_src",
            pa.table(
                {
                    "person_id": pa.array([m.person for m in order], pa.int64()),
                    "measurement_concept_id": pa.array([m.concept for m in order], pa.int64()),
                    "measurement_date": pa.array([day(m.offset) for m in order], pa.date32()),
                    "value_as_number": pa.array([m.value for m in order], pa.float64()),
                    "unit_concept_id": pa.array([m.unit for m in order], pa.int64()),
                    "range_low": pa.array([m.low for m in order], pa.float64()),
                    "range_high": pa.array([m.high for m in order], pa.float64()),
                }
            ),
        )
        connection.execute("CREATE OR REPLACE TABLE measurement AS SELECT * FROM m_src")
        connection.unregister("m_src")
        assert by_row(adapter, MeasurementValues(window=WINDOW)) == {
            0: {"Hemoglobin (mg/dL)": 3.25}
        }


def test_a_measured_value_of_zero_is_extracted_as_a_stored_zero() -> None:
    adapter = build_cdm(2, measurements=[Measurement(0, 21, -3, 0.0)])
    data, reference = run_analyses(adapter, [MeasurementValues(window=WINDOW)], CONTEXT)
    assert data.select(["row_id", "value"]).to_pylist() == [{"row_id": 0, "value": 0.0}]
    row = reference.to_pylist()[0]
    assert row["missing_means_zero"] is False
    assert row["is_binary"] is False


def test_each_unit_gives_its_own_covariate_and_a_missing_unit_is_unit_zero() -> None:
    adapter = build_cdm(
        2,
        measurements=[
            Measurement(0, 21, -3, 13.0, unit=8713),
            Measurement(0, 21, -3, 130.0, unit=8840),
            Measurement(1, 21, -3, 12.0, unit=8713),
            Measurement(1, 21, -4, 5.0, unit=None),
            Measurement(1, 22, -4, 1.5, unit=999),
        ],
    )
    analysis = MeasurementValues(window=WINDOW)
    data, reference = run_analyses(adapter, [analysis], CONTEXT)
    rows = {(r["concept_id"], r["unit_concept_id"]): r for r in reference.to_pylist()}
    assert set(rows) == {(21, 8713), (21, 8840), (21, 0), (22, 999)}
    assert rows[(21, 0)]["name"].endswith("Hemoglobin (no unit)")
    assert rows[(22, 999)]["name"].endswith("Creatinine (unit 999)")
    identity = analysis_identity(analysis)
    for (concept, unit), row in rows.items():
        assert row["value_concept_id"] is None
        assert row["covariate_id"] == covariate_id((identity, concept, unit, None, -30, -1))
    assert by_row(adapter, analysis) == {
        0: {"Hemoglobin (g/dL)": 13.0, "Hemoglobin (mg/dL)": 130.0},
        1: {"Hemoglobin (g/dL)": 12.0, "Hemoglobin (no unit)": 5.0, "Creatinine (unit 999)": 1.5},
    }
    assert data.num_rows == 5


def test_a_person_without_measurements_has_no_row() -> None:
    adapter = build_cdm(3, measurements=[Measurement(1, 21, -3, 9.0)])
    data, _ = run_analyses(adapter, [MeasurementValues(window=WINDOW)], CONTEXT)
    assert data.column("row_id").to_pylist() == [1]


def test_excluded_concepts_drop_measurement_covariates() -> None:
    adapter = build_cdm(1, measurements=[Measurement(0, 21, -3, 9.0), Measurement(0, 22, -3, 1.0)])
    result = by_row(adapter, MeasurementValues(window=WINDOW), exclude_concepts=[21])
    assert result == {0: {"Creatinine (mg/dL)": 1.0}}


def ranged(person: int, offset: int, value: float | None, low: float | None = 10.0) -> Measurement:
    return Measurement(person, 21, offset, value, low=low, high=None if low is None else 20.0)


def test_range_groups_class_values_below_within_and_above_with_the_ends_within() -> None:
    adapter = build_cdm(
        6,
        measurements=[
            ranged(0, -3, 9.99),
            ranged(1, -3, 10.0),  # equal to range_low: within
            ranged(2, -3, 20.0),  # equal to range_high: within
            ranged(3, -3, 20.5),
            ranged(4, -3, 50.0, low=None),  # no normal range: not classed
            ranged(5, -3, None),  # no value: not classed
        ],
    )
    analysis = MeasurementValues(window=WINDOW, as_range_groups=True)
    assert by_row(adapter, analysis) == {
        0: {"Hemoglobin (mg/dL): below normal range": 1.0},
        1: {"Hemoglobin (mg/dL): within normal range": 1.0},
        2: {"Hemoglobin (mg/dL): within normal range": 1.0},
        3: {"Hemoglobin (mg/dL): above normal range": 1.0},
    }
    _, reference = run_analyses(adapter, [analysis], CONTEXT)
    identity = analysis_identity(analysis)
    for row in reference.to_pylist():
        group = row["name"].split(": ")[-1].split()[0]
        assert row["value_concept_id"] == RANGE_GROUPS[group]
        assert row["unit_concept_id"] == 8840
        assert row["is_binary"] is True
        assert row["missing_means_zero"] is True
        assert row["covariate_id"] == covariate_id(
            (identity, 21, 8840, RANGE_GROUPS[group], -30, -1)
        )
    assert len(set(reference.column("covariate_id").to_pylist())) == 3


@pytest.mark.parametrize(
    ("aggregate", "expected"),
    [("last", "below"), ("min", "below"), ("max", "above"), ("mean", "within")],
)
def test_range_groups_pick_one_group_by_the_aggregate(aggregate: str, expected: str) -> None:
    # Values 25 (above), 15 (within) and, on the last day twice, 30 (above) and 5 (below).
    # The lower value wins the tie for "last"; the mean is 18.75, within 10 to 20.
    values = [ranged(0, -20, 25.0), ranged(0, -10, 15.0), ranged(0, -2, 30.0), ranged(0, -2, 5.0)]
    adapter = build_cdm(1, measurements=values)
    analysis = MeasurementValues(
        window=WINDOW,
        aggregate=aggregate,  # type: ignore[arg-type]
        as_range_groups=True,
    )
    assert by_row(adapter, analysis) == {0: {f"Hemoglobin (mg/dL): {expected} normal range": 1.0}}


def test_the_query_returns_unit_and_value_concept_columns() -> None:
    adapter = build_cdm(1, measurements=[ranged(0, -3, 9.0)])
    numeric = raw(adapter, MeasurementValues(window=WINDOW))
    assert numeric == [
        {
            "row_id": 0,
            "covariate_key": 21,
            "covariate_name": "Hemoglobin (mg/dL)",
            "value": 9.0,
            "unit_concept_id": 8840,
            "value_concept_id": None,
        }
    ]
    groups = raw(adapter, MeasurementValues(window=WINDOW, as_range_groups=True))
    assert groups[0]["value_concept_id"] == RANGE_GROUPS["below"]


# CohortPresence


def test_cohort_presence_counts_cohort_entries_that_overlap_the_window() -> None:
    adapter = build_cdm(
        5,
        cohorts=[
            (7, 0, -40, -30),  # ends on the window's first day
            (7, 1, -1, 30),  # starts on the window's last day
            (7, 2, -60, -31),  # ends the day before the window
            (7, 3, 0, 10),  # starts on the index date
            (8, 3, -5, -5),
            (9, 4, -5, -5),  # a cohort that is not asked for
        ],
    )
    analysis = CohortPresence(cohorts=[pg.Cohort(7, name="Diabetes"), pg.Cohort(8)], window=WINDOW)
    assert by_row(adapter, analysis) == {
        0: {"Diabetes": 1.0},
        1: {"Diabetes": 1.0},
        3: {"Cohort 8": 1.0},
    }
    _, reference = run_analyses(adapter, [analysis], CONTEXT)
    rows = reference.to_pylist()
    assert sorted(r["concept_id"] for r in rows) == [7, 8]
    assert {r["name"] for r in rows} == {
        "cohort (days -30 to -1): Diabetes",
        "cohort (days -30 to -1): Cohort 8",
    }
    assert all(r["is_binary"] and r["missing_means_zero"] for r in rows)


def test_cohort_presence_with_all_history_and_repeated_entries() -> None:
    adapter = build_cdm(1, cohorts=[(7, 0, -9000, -8000), (7, 0, -3, -3)])
    analysis = CohortPresence(cohorts=[pg.Cohort(7)])
    assert analysis.window == Window(None, -1)
    assert by_row(adapter, analysis) == {0: {"Cohort 7": 1.0}}


def test_excluded_concepts_never_drop_a_cohort_covariate() -> None:
    adapter = build_cdm(1, cohorts=[(11, 0, -3, -3)])
    analysis = CohortPresence(cohorts=[pg.Cohort(11)], window=WINDOW)
    assert by_row(adapter, analysis, exclude_concepts=[11]) == {0: {"Cohort 11": 1.0}}


def test_cohort_presence_without_generated_cohorts_raises() -> None:
    context = dataclasses.replace(CONTEXT, generated_cohorts=None)
    with pytest.raises(SpecError, match="generated cohorts"):
        CohortPresence(cohorts=[pg.Cohort(7)]).build_sql(context)


def test_cohort_presence_with_a_cohort_without_id_raises() -> None:
    cohort = pg.Cohort(definition='{"PrimaryCriteria": {}}')
    with pytest.raises(SpecError, match="no id"):
        CohortPresence(cohorts=[cohort]).build_sql(CONTEXT)


# Covariate identity


# Covariate ids computed at commit fb03653, before milestone 2 changed the identity code.
PINNED = [
    (Demographics(), 8507, None, None, 7564778148350879559),
    (Demographics(), -113, None, None, 6479726052200466218),
    (Demographics(age="years", index_year=True), -1, None, None, 1136517196157883138),
    (Demographics(index_month=True), -206, None, None, 7702966724511222334),
    (Demographics(index_year=True), -2015, None, None, 4080732843680280803),
    (Concepts(domain="condition", window=Window(-365, -1)), 192671, -365, -1, 7490811880323407536),
    (
        Concepts(domain="condition", window=Window(-30, 0), ancestors=True),
        192671,
        -30,
        0,
        5441327507194503790,
    ),
    (
        Concepts(domain="drug", window=Window(-365, 0), eras=True),
        1118084,
        -365,
        0,
        7689530024515187603,
    ),
    (
        Concepts(name="x", domain="measurement", window=Window(-365, -1)),
        3012888,
        -365,
        -1,
        3583845098381482971,
    ),
    (RiskScore(score="charlson"), 0, None, -1, 4953955287578110639),
    (RiskScore(score="charlson", window=Window(None, 0)), 0, None, 0, 2636092826892851044),
]


@pytest.mark.parametrize(("analysis", "key", "start", "end", "expected"), PINNED)
def test_ids_of_analyses_that_existed_before_milestone_2_are_unchanged(
    analysis: CovariateAnalysis, key: int, start: int | None, end: int | None, expected: int
) -> None:
    assert covariate_id((analysis_identity(analysis), key, None, None, start, end)) == expected


def test_ids_from_run_analyses_are_the_ids_of_fb03653() -> None:
    adapter = build_cdm(1, eras=[(0, 11, -3, -3), (0, 13, -3, -3)])
    adapter.execute(
        "CREATE TABLE condition_occurrence AS SELECT person_id, condition_concept_id, "
        "condition_era_start_date AS condition_start_date FROM condition_era"
    )
    adapter.execute(
        "CREATE TABLE person AS SELECT CAST(0 AS BIGINT) AS person_id, 1972 AS year_of_birth, "
        "CAST(8507 AS BIGINT) AS gender_concept_id, CAST(0 AS BIGINT) AS race_concept_id, "
        "CAST(0 AS BIGINT) AS ethnicity_concept_id"
    )
    analyses = [
        Demographics(),
        Concepts(domain="condition", window=WINDOW),
        Concepts(domain="drug", window=WINDOW, eras=True),
    ]
    _, reference = run_analyses(adapter, analyses, CONTEXT)
    ids = {(r["analysis"], r["concept_id"]): r["covariate_id"] for r in reference.to_pylist()}
    concepts = 'Concepts{"ancestors":false,"domain":"condition","eras":false}'
    assert ids[("Demographics", 8507)] == 7564778148350879559
    assert ids[(concepts, 11)] == 4388883106674060710
    drug_eras = 'Concepts{"ancestors":false,"domain":"drug","eras":true}'
    assert ids[(drug_eras, 13)] == 3400592098102086880


def test_identity_holds_only_the_settings_that_change_a_covariate() -> None:
    assert analysis_identity(Demographics(race=True, age="years")) == "Demographics"
    assert (
        analysis_identity(ConceptCounts(domain="visit", window=Window(-30, -1), name="v"))
        == 'ConceptCounts{"domain":"visit"}'
    )
    assert (
        analysis_identity(MeasurementValues(aggregate="max", as_range_groups=True))
        == 'MeasurementValues{"aggregate":"max","as_range_groups":true}'
    )
    assert analysis_identity(CohortPresence(cohorts=[pg.Cohort(7, name="a")])) == "CohortPresence"
    assert analysis_identity(Events(domains=["drug"])) == "Events"
    assert analysis_identity(RiskScore(score="chads2")) == 'RiskScore{"score":"chads2"}'


def test_adding_or_renaming_a_cohort_does_not_change_another_cohorts_id() -> None:
    adapter = build_cdm(1, cohorts=[(7, 0, -3, -3), (8, 0, -3, -3)])
    one = CohortPresence(cohorts=[pg.Cohort(7, name="Diabetes")], window=WINDOW)
    two = CohortPresence(
        name="renamed", cohorts=[pg.Cohort(8), pg.Cohort(7, name="Type 2 diabetes")], window=WINDOW
    )
    _, first = run_analyses(adapter, [one], CONTEXT)
    _, second = run_analyses(adapter, [two], CONTEXT)
    id_of_7 = {r["concept_id"]: r["covariate_id"] for r in second.to_pylist()}[7]
    assert first.column("covariate_id").to_pylist() == [id_of_7]


def test_adding_an_events_domain_does_not_change_an_identity() -> None:
    assert analysis_identity(Events(domains=["drug"])) == analysis_identity(
        Events(domains=["drug", "condition"])
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class CustomCohorts(CovariateAnalysis):
    cohort: pg.Cohort
    threshold: int = 1


def test_a_custom_analysis_is_identified_by_module_and_fields_without_nested_names() -> None:
    first = CustomCohorts(cohort=pg.Cohort(7, name="a"))
    renamed = CustomCohorts(cohort=pg.Cohort(7, name="b"), name="other")
    assert analysis_identity(first) == analysis_identity(renamed)
    assert analysis_identity(first).startswith(f"{__name__}.CustomCohorts{{")
    assert analysis_identity(first) != analysis_identity(
        CustomCohorts(cohort=pg.Cohort(7), threshold=2)
    )


def test_two_analyses_differing_only_in_a_setting_outside_the_identity_are_caught() -> None:
    # The same cohort twice in one window would be one covariate from two analyses.
    adapter = build_cdm(1, cohorts=[(7, 0, -3, -3)])
    analyses = [
        CohortPresence(cohorts=[pg.Cohort(7)], window=WINDOW),
        CohortPresence(cohorts=[pg.Cohort(7), pg.Cohort(8)], window=WINDOW),
    ]
    with pytest.raises(pg.SpecError, match="use cohort 7 with the same window"):
        Covariates(analyses)
    # run_analyses still refuses them if they get that far.
    with pytest.raises(pg.DataError, match="same covariate"):
        run_analyses(adapter, analyses, CONTEXT)


# Covariates.default() end to end on Eunomia


def eunomia_problem() -> pg.Problem:
    return pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(3),
        time_at_risk=pg.TimeAtRisk(1, 365),
        first_entry_only=False,
        min_prior_observation=0,
        prior_outcome="keep",
    )


def presence(data: pg.PredictionData) -> dict[tuple[int, str, int, int | None], float]:
    """{(person, analysis, concept, window start): value} of extracted covariates."""
    reference = {r["covariate_id"]: r for r in data.covariate_data.reference.to_pylist()}
    persons = data.population.column("person_id").to_pylist()
    result = {}
    for row in data.covariate_data.to_arrow().to_pylist():
        ref = reference[row["covariate_id"]]
        key = (persons[row["row_id"]], ref["analysis"], ref["concept_id"], ref["window_start"])
        result[key] = row["value"]
    return result


@pytest.mark.parametrize("end_day", [-1, 0])
def test_the_default_covariates_extract_on_eunomia(cdm: pg.CdmDatabase, end_day: int) -> None:
    data = pg.extract(eunomia_problem(), cdm, covariates=pg.Covariates.default(end_day=end_day))
    reference = data.covariate_data.reference
    windowed = [r for r in reference.to_pylist() if r["analysis"] != "Demographics"]
    assert {r["window_end"] for r in windowed} == {end_day}
    assert {r["window_start"] for r in windowed} <= {-365, -60, -30, -7, -1, None}
    assert {-365, -30, None} <= {r["window_start"] for r in windowed}
    analyses = set(reference.column("analysis").to_pylist())
    assert (
        'Concepts{"ancestors":true,"domain":"condition","eras":false,"value":"count"}' in analyses
    )
    assert (
        'Concepts{"ancestors":true,"domain":"condition","eras":false,"value":"recency"}' in analyses
    )
    assert "Demographics" in analyses
    long = data.covariate_data.to_arrow()
    keys = list(zip(long["row_id"].to_pylist(), long["covariate_id"].to_pylist(), strict=True))
    assert keys == sorted(keys) and len(set(keys)) == len(keys)
    assert data.covariate_data.shape[0] == data.population.num_rows

    plp_data = pg.extract(eunomia_problem(), cdm, covariates=pg.Covariates.plp(end_day=end_day))
    plp_ref = plp_data.covariate_data.reference
    plp_windowed = [r for r in plp_ref.to_pylist() if r["analysis"] != "Demographics"]
    assert {r["window_end"] for r in plp_windowed} == {end_day}
    assert {r["window_start"] for r in plp_windowed} == {-365, -30, None}
    plp_analyses = set(plp_ref.column("analysis").to_pylist())
    for domain in ("condition", "drug", "procedure", "measurement", "observation"):
        ancestors = "true" if domain in ("condition", "drug") else "false"
        assert (
            f'Concepts{{"ancestors":{ancestors},"domain":"{domain}","eras":false}}' in plp_analyses
        )
    assert 'RiskScore{"score":"charlson"}' in plp_analyses
    assert "Demographics" in plp_analyses


def test_default_covariates_ending_on_day_0_contain_those_ending_on_day_minus_1(
    cdm: pg.CdmDatabase,
) -> None:
    before = presence(pg.extract(eunomia_problem(), cdm, covariates=pg.Covariates.default()))
    including = presence(
        pg.extract(eunomia_problem(), cdm, covariates=pg.Covariates.default(end_day=0))
    )
    for key, value in before.items():
        assert including.get(key, 0.0) >= value
    assert len(including) > len(before)


@dataclass(frozen=True, slots=True, kw_only=True)
class FixedKey(CovariateAnalysis):
    """A custom analysis whose key is a number of its own, here 11."""

    def build_sql(self, context: ExtractionContext) -> str:
        return (
            "SELECT c.row_id AS row_id, CAST(11 AS BIGINT) AS covariate_key, "
            "'eleven' AS covariate_name, CAST(1 AS REAL) AS value "
            f"FROM {context.cohort_table} c"
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class FixedConcept(FixedKey):
    """The same query, declaring that its key is a concept id."""

    covariate_key_is_concept: ClassVar[bool] = True


def test_excluded_concepts_do_not_filter_a_custom_analysis_key() -> None:
    # Found by the milestone 2 review: a custom analysis's key was filtered as a concept
    # id, so a covariate whose key happened to equal an excluded concept vanished.
    adapter = build_cdm(1)
    assert by_row(adapter, FixedKey(), exclude_concepts=[11]) == {0: {"eleven": 1.0}}


def test_a_custom_analysis_that_declares_concept_keys_is_filtered() -> None:
    adapter = build_cdm(1)
    assert by_row(adapter, FixedConcept(), exclude_concepts=[11]) == {}
    assert by_row(adapter, FixedConcept(), exclude_concepts=[12]) == {0: {"eleven": 1.0}}
