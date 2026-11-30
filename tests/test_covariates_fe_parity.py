"""Covariate parity with R FeatureExtraction 3.13.0 on Eunomia (GiBleed), cohort 1.

The reference is ``tests/fixtures/featureextraction/*.parquet``, written by
``make-fixtures.R``: every window ends on day 0, the long-term window starts on day -365
and the short-term window on day -30. There, ``row_id`` is the ``subject_id`` of the
cohort entry (one entry per person), so it is matched to prognos through the
population's ``person_id``.

Covariates are compared per person, covariate by covariate, matched by FeatureExtraction
analysis and concept id (or, for demographics that are not concepts, by what the
covariate name says), never by arithmetic on prognos' covariate ids.

Not covered by this parity test, because the fixture has no rows for them on Eunomia:
race and ethnicity (4, 5), devices (602), measurement values (706) and measurement range
groups (710); Eunomia records no measurement values or normal ranges. The risk scores
(901 to 904) belong to the risk score tests. Visit counts by visit concept (923) have no
prognos equivalent.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

import pyarrow.parquet as pq
import pytest

import prognos as pg
from prognos._data import extract
from prognos.covariates import (
    ConceptCounts,
    Concepts,
    CovariateAnalysis,
    Covariates,
    Demographics,
    Domain,
    Window,
)

FE = Path(__file__).parent / "fixtures" / "featureextraction"
LONG, SHORT = Window(-365, 0), Window(-30, 0)

pytestmark = pytest.mark.skipif(
    not (FE / "covariates.parquet").is_file(),
    reason="The FeatureExtraction fixtures (tests/fixtures/featureextraction/*.parquet) "
    "are missing; run make-fixtures.R in that folder.",
)

Pairs = dict[tuple[int, int], float]
"""{(person_id, concept id or other key): value}."""


def concepts(domain: str, *, eras: bool = False, ancestors: bool = False) -> str:
    a, e = str(ancestors).lower(), str(eras).lower()
    return f'Concepts{{"ancestors":{a},"domain":"{domain}","eras":{e}}}'


# FeatureExtraction analysis id: (prognos analysis identity, window start). The prognos
# analysis gives exactly the same covariates.
EQUAL: dict[int, tuple[str, int]] = {
    102: (concepts("condition"), -365),
    104: (concepts("condition"), -30),
    202: (concepts("condition", eras=True), -365),
    204: (concepts("condition", eras=True), -30),
    302: (concepts("drug"), -365),
    304: (concepts("drug"), -30),
    402: (concepts("drug", eras=True), -365),
    502: (concepts("procedure"), -365),
    702: (concepts("measurement"), -365),
    802: (concepts("observation"), -365),
    905: ('ConceptCounts{"domain":"condition"}', -365),
    908: ('ConceptCounts{"domain":"drug"}', -365),
    911: ('ConceptCounts{"domain":"procedure"}', -365),
    914: ('ConceptCounts{"domain":"measurement"}', -365),
    917: ('ConceptCounts{"domain":"observation"}', -365),
    920: ('ConceptCounts{"domain":"visit"}', -365),
}

# Group eras: prognos uses FeatureExtraction's rule for groups (ATC classes and ingredients
# for drugs; SNOMED conditions below "clinical finding", without vague names).
GROUPS: dict[int, tuple[str, int]] = {
    210: (concepts("condition", eras=True, ancestors=True), -365),
    410: (concepts("drug", eras=True, ancestors=True), -365),
}

DEMOGRAPHICS = {1: "gender", 2: "age", 3: "age group", 6: "index year", 7: "index month"}
NOT_COMPARED = {
    901: "Charlson index: tested with the risk scores",
    903: "CHADS2: tested with the risk scores",
    904: "CHA2DS2-VASc: tested with the risk scores",
    923: "visit counts by visit concept: no prognos equivalent",
}


def analyses() -> list[CovariateAnalysis]:
    result: list[CovariateAnalysis] = [
        Demographics(age="years", index_year=True, index_month=True),
        Demographics(name="age groups", age="five_year_groups", sex=False),
    ]
    domains: tuple[Domain, ...] = ("condition", "drug", "procedure", "measurement", "observation")
    for domain in domains:
        result.append(Concepts(domain=domain, window=LONG))
        result.append(ConceptCounts(domain=domain, window=LONG))
    result.append(ConceptCounts(domain="visit", window=LONG))
    for domain in ("condition", "drug"):
        result.append(Concepts(domain=domain, window=SHORT))  # type: ignore[arg-type]
        for ancestors in (False, True):
            result.append(
                Concepts(domain=domain, window=LONG, eras=True, ancestors=ancestors)  # type: ignore[arg-type]
            )
    result.append(Concepts(domain="condition", window=SHORT, eras=True))
    return result


class Extracted:
    """prognos' covariates by (analysis identity, window start), and the reference."""

    def __init__(self, data: pg.PredictionData) -> None:
        self.persons = set(data.population.column("person_id").to_pylist())
        self.reference = {r["covariate_id"]: r for r in data.covariate_data.reference.to_pylist()}
        persons = data.population.column("person_id").to_pylist()
        self.by_analysis: dict[tuple[str, int | None], Pairs] = defaultdict(dict)
        self.demographics: dict[str, Pairs] = defaultdict(dict)
        for row in data.covariate_data.to_arrow().to_pylist():
            ref = self.reference[row["covariate_id"]]
            person = persons[row["row_id"]]
            value = float(row["value"])
            self.by_analysis[(ref["analysis"], ref["window_start"])][
                (person, ref["concept_id"])
            ] = value
            if ref["analysis"] == "Demographics":
                kind, key = demographic(ref["name"], ref["concept_id"])
                self.demographics[kind][(person, key)] = value


def demographic(name: str, concept_id: int) -> tuple[str, int]:
    """Return (kind, key) of a demographic covariate from its name, on either side.

    Gender is keyed by its concept, age by 0, the others by the number in the name.
    """
    name = name.lower()
    if name.startswith(("gender", "sex")):
        return "gender", concept_id
    if name == "age in years":
        return "age", 0
    match = re.match(r"(age group|index year|index month):\s*(\d+)", name)
    assert match is not None, name
    return match.group(1), int(match.group(2))


@pytest.fixture(scope="module")
def extracted(eunomia_file: Path) -> Iterator[Extracted]:
    cdm = pg.eunomia()
    problem = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(3),
        time_at_risk=pg.TimeAtRisk(1, 365),
        first_entry_only=False,
        min_prior_observation=0,
        prior_outcome="keep",
    )
    try:
        yield Extracted(extract(problem, cdm, covariates=Covariates(analyses())))
    finally:
        cdm.close()


@pytest.fixture(scope="module")
def reference_covariates() -> dict[int, list[tuple[int, int, float, str]]]:
    """FeatureExtraction's covariates by analysis: (person, concept id, value, name)."""
    names = {r["covariate_id"]: r for r in pq.read_table(FE / "covariate_ref.parquet").to_pylist()}
    result: dict[int, list[tuple[int, int, float, str]]] = defaultdict(list)
    for row in pq.read_table(FE / "covariates.parquet").to_pylist():
        ref = names[row["covariate_id"]]
        result[int(ref["analysis_id"])].append(
            (
                int(row["row_id"]),
                int(ref["concept_id"]),
                float(row["covariate_value"]),
                str(ref["covariate_name"]),
            )
        )
    return result


def fe_pairs(
    reference: dict[int, list[tuple[int, int, float, str]]], analysis_id: int, persons: set[int]
) -> Pairs:
    return {(p, c): v for p, c, v, _ in reference[analysis_id] if p in persons}


def test_every_analysis_in_the_fixture_is_compared_or_explained(
    reference_covariates: dict[int, list[tuple[int, int, float, str]]],
) -> None:
    compared = set(EQUAL) | set(GROUPS) | set(DEMOGRAPHICS)
    assert set(reference_covariates) == compared | set(NOT_COMPARED)


def test_the_population_holds_the_people_of_the_reference(
    extracted: Extracted, reference_covariates: dict[int, list[tuple[int, int, float, str]]]
) -> None:
    reference_persons = {p for p, _, _, _ in reference_covariates[1]}
    # 44 of the 1,844 cohort entries start outside an observation period; prognos drops
    # them, FeatureExtraction does not look at observation periods.
    assert extracted.persons <= reference_persons
    assert len(reference_persons) == 1844
    assert len(extracted.persons) == 1800


@pytest.mark.parametrize("analysis_id", sorted(EQUAL))
def test_covariates_equal_those_of_feature_extraction(
    analysis_id: int,
    extracted: Extracted,
    reference_covariates: dict[int, list[tuple[int, int, float, str]]],
) -> None:
    expected = fe_pairs(reference_covariates, analysis_id, extracted.persons)
    assert expected, "the comparison would be empty"
    assert extracted.by_analysis[EQUAL[analysis_id]] == expected


@pytest.mark.parametrize("analysis_id", sorted(DEMOGRAPHICS))
def test_demographics_equal_those_of_feature_extraction(
    analysis_id: int,
    extracted: Extracted,
    reference_covariates: dict[int, list[tuple[int, int, float, str]]],
) -> None:
    expected: Pairs = {}
    for person, concept_id, value, name in reference_covariates[analysis_id]:
        if person in extracted.persons:
            kind, key = demographic(name, concept_id)
            assert kind == DEMOGRAPHICS[analysis_id]
            expected[(person, key)] = value
    assert len({p for p, _ in expected}) == len(extracted.persons)
    assert extracted.demographics[DEMOGRAPHICS[analysis_id]] == expected


@pytest.mark.parametrize("analysis_id", sorted(GROUPS))
def test_concepts_with_ancestors_equal_the_eras_plus_the_group_eras_of_feature_extraction(
    analysis_id: int,
    extracted: Extracted,
    reference_covariates: dict[int, list[tuple[int, int, float, str]]],
) -> None:
    # Concepts(eras=True, ancestors=True) is the recorded concept plus its groups:
    # FeatureExtraction's era analysis (202, 402) plus its group era analysis (210, 410).
    groups = fe_pairs(reference_covariates, analysis_id, extracted.persons)
    eras = fe_pairs(reference_covariates, analysis_id - 8, extracted.persons)
    assert groups and eras
    assert extracted.by_analysis[GROUPS[analysis_id]] == {**eras, **groups}
