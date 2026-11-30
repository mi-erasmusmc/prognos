"""Concepts(ancestors=True): which ancestors count as groups (FeatureExtraction's rule)."""

from __future__ import annotations

from datetime import date

import duckdb
import pyarrow as pa
import pytest

from prognos._db.connection import DuckDBAdapter
from prognos._errors import SpecError
from prognos.covariates import Concepts, Window
from prognos.extend import ExtractionContext

CONTEXT = ExtractionContext(dialect="duckdb", cdm_schema="main", cohort_table="cohort_rows")
INDEX = date(2020, 6, 1)
ROOT = 441840  # SNOMED "Clinical finding"

CONCEPTS = [
    # id, name, domain, vocabulary, class, standard, code
    (ROOT, "Clinical finding", "Condition", "SNOMED", "Clinical Finding", "S", "404684003"),
    (100, "Disorder of lung", "Condition", "SNOMED", "Clinical Finding", "S", "1"),
    (101, "Respiratory disease", "Condition", "SNOMED", "Clinical Finding", "S", "2"),
    (102, "Asthma", "Condition", "SNOMED", "Clinical Finding", "S", "3"),
    (103, "Allergic asthma", "Condition", "SNOMED", "Clinical Finding", "S", "4"),
    (433736, "Obesity", "Condition", "SNOMED", "Clinical Finding", "S", "5"),
    (104, "Morbid obesity", "Condition", "SNOMED", "Clinical Finding", "S", "6"),
    (105, "Asthma education", "Observation", "SNOMED", "Procedure", "S", "7"),
    (200, "Paracetamol 500 mg tablet", "Drug", "RxNorm", "Clinical Drug", "S", "8"),
    (201, "Paracetamol", "Drug", "RxNorm", "Ingredient", "S", "9"),
    (202, "Anilides", "Drug", "ATC", "ATC 4th", "C", "N02BE"),
    (203, "paracetamol; oral", "Drug", "ATC", "ATC 5th", "C", "N02BE01"),
    (204, "Nervous system", "Drug", "ATC", "ATC 1st", "C", "N"),
    (205, "Analgesic class", "Drug", "NDFRT", "Pharmacologic Class", "C", "N0000"),
]
ANCESTORS = [
    # ancestor, descendant, minimum levels of separation
    *[(c[0], c[0], 0) for c in CONCEPTS],
    (ROOT, 100, 3), (ROOT, 101, 2), (ROOT, 102, 3), (ROOT, 103, 4), (ROOT, 105, 3),
    (ROOT, 433736, 1), (ROOT, 104, 2),
    (100, 103, 2), (101, 103, 2), (102, 103, 1), (105, 103, 1),
    (433736, 104, 1),
    (201, 200, 1), (202, 200, 2), (203, 200, 2), (204, 200, 5), (205, 200, 3),
    (202, 201, 1), (203, 201, 1), (204, 201, 4), (205, 201, 2),
]  # fmt: skip


@pytest.fixture
def adapter() -> DuckDBAdapter:
    connection = duckdb.connect()

    def table(name: str, columns: dict[str, list[object]]) -> None:
        connection.register(f"{name}_src", pa.table(columns))
        connection.execute(f"CREATE TABLE {name} AS SELECT * FROM {name}_src")
        connection.unregister(f"{name}_src")

    table("cohort_rows", {"row_id": [0, 1], "person_id": [0, 1], "index_date": [INDEX, INDEX]})
    names = ("concept_id", "concept_name", "domain_id", "vocabulary_id", "concept_class_id",
             "standard_concept", "concept_code")  # fmt: skip
    table("concept", {name: [c[i] for c in CONCEPTS] for i, name in enumerate(names)})
    table(
        "concept_ancestor",
        {
            "ancestor_concept_id": [a[0] for a in ANCESTORS],
            "descendant_concept_id": [a[1] for a in ANCESTORS],
            "min_levels_of_separation": [a[2] for a in ANCESTORS],
        },
    )
    day = date(2020, 5, 20)
    table(
        "condition_occurrence",
        {
            "person_id": [0, 1],
            "condition_concept_id": [103, 104],
            "condition_start_date": [day] * 2,
        },
    )
    table(
        "drug_exposure",
        {"person_id": [0], "drug_concept_id": [200], "drug_exposure_start_date": [day]},
    )
    table(
        "drug_era",
        {
            "person_id": [0],
            "drug_concept_id": [201],
            "drug_era_start_date": [day],
            "drug_era_end_date": [day],
        },
    )
    return DuckDBAdapter(connection)


def pairs(adapter: DuckDBAdapter, analysis: Concepts) -> set[tuple[int, int]]:
    result = adapter.fetch_arrow(analysis.build_sql(CONTEXT))
    rows = result.to_pylist()
    assert len(rows) == len({(r["row_id"], r["covariate_key"]) for r in rows})
    assert all(r["value"] == 1 for r in rows)
    return {(r["row_id"], r["covariate_key"]) for r in rows}


def test_condition_groups_are_specific_conditions_below_clinical_finding(
    adapter: DuckDBAdapter,
) -> None:
    found = pairs(adapter, Concepts(domain="condition", window=Window(-30, -1), ancestors=True))
    assert found == {
        (0, 103),  # the recorded concept itself
        (0, 102),  # Asthma: three levels below the root
        # not 100: "Disorder of ..." is a vague heading; not 101: only two levels below
        # the root; not 105: not a condition; not the root.
        (1, 104),  # the recorded concept itself, although it is only two levels down
        (1, 433736),  # Obesity: one level down, but on the list of groups that are kept
    }


def test_drug_groups_are_atc_classes_and_standard_drug_concepts(adapter: DuckDBAdapter) -> None:
    found = pairs(adapter, Concepts(domain="drug", window=Window(-30, -1), ancestors=True))
    # The drug, its ingredient, and ATC classes of the first to fourth level; not the
    # fifth-level ATC code and not a class from another vocabulary.
    assert found == {(0, 200), (0, 201), (0, 202), (0, 204)}


def test_drug_era_groups_are_atc_classes_and_ingredients(adapter: DuckDBAdapter) -> None:
    found = pairs(
        adapter, Concepts(domain="drug", window=Window(-30, -1), eras=True, ancestors=True)
    )
    assert found == {(0, 201), (0, 202), (0, 204)}


def test_without_ancestors_only_the_recorded_concept_is_a_covariate(
    adapter: DuckDBAdapter,
) -> None:
    assert pairs(adapter, Concepts(domain="condition", window=Window(-30, -1))) == {
        (0, 103),
        (1, 104),
    }


@pytest.mark.parametrize("domain", ["procedure", "measurement", "observation", "device", "visit"])
def test_other_domains_have_no_groups(domain: str) -> None:
    with pytest.raises(SpecError, match="Groups are defined for conditions and drugs only"):
        Concepts(domain=domain, ancestors=True)  # type: ignore[arg-type]


def test_an_excluded_drug_does_not_come_back_through_its_groups(adapter: DuckDBAdapter) -> None:
    # Found by the milestone 2 review: the target drug was dropped as a covariate but its
    # records still gave its ingredient and its ATC classes.
    from prognos._db.covariates import run_analyses

    analysis = Concepts(domain="drug", window=Window(-30, -1), ancestors=True)
    data, reference = run_analyses(adapter, [analysis], CONTEXT, exclude_concepts=[201])
    assert data.num_rows == 0 and reference.num_rows == 0
    eras = Concepts(domain="drug", window=Window(-30, -1), eras=True, ancestors=True)
    data, _ = run_analyses(adapter, [eras], CONTEXT, exclude_concepts=[201])
    assert data.num_rows == 0
    # Without descendants only the ingredient itself is excluded: the tablet still counts,
    # with the ATC classes, but the excluded ingredient is not a covariate.
    _, reference = run_analyses(
        adapter, [analysis], CONTEXT, exclude_concepts=[201], exclude_descendants=False
    )
    assert sorted(reference.column("concept_id").to_pylist()) == [200, 202, 204]


def test_an_excluded_condition_does_not_come_back_through_its_groups(
    adapter: DuckDBAdapter,
) -> None:
    from prognos._db.covariates import run_analyses

    analysis = Concepts(domain="condition", window=Window(-30, -1), ancestors=True)
    _, reference = run_analyses(adapter, [analysis], CONTEXT, exclude_concepts=[103])
    # Person 0's only record is excluded, so its group "Asthma" is gone too.
    assert sorted(reference.column("concept_id").to_pylist()) == [104, 433736]
