"""The comorbidity scores on hand-built CDM tables, and Charlson against R on Eunomia."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import prognos as pg
from prognos._db.connection import DuckDBAdapter
from prognos._db.covariates import analysis_identity
from prognos._db.risk_scores import CHA2DS2_VASC, CHADS2, CHARLSON, DCSI
from prognos.covariates import Covariates, RiskScore, Window
from prognos.extend import ExtractionContext

from .conftest import FIXTURES

BASE = date(2015, 6, 1)
CONTEXT = ExtractionContext(dialect="duckdb", cdm_schema="main", cohort_table="cohort_rows")

Era = tuple[int, int, int, int]
"""(person, condition concept, start day, end day), days relative to the index date."""


def _table(connection: duckdb.DuckDBPyConnection, name: str, columns: dict[str, pa.Array]) -> None:
    connection.register(f"{name}_src", pa.table(columns))
    connection.execute(f"CREATE TABLE {name} AS SELECT * FROM {name}_src")
    connection.unregister(f"{name}_src")


def tiny_cdm(
    people: Sequence[tuple[int, int]],
    eras: Sequence[Era] = (),
    *,
    ancestors: Sequence[tuple[int, int]] = (),
    concepts: Sequence[tuple[int, str, str, str | None]] = (),
    maps_to: Sequence[tuple[int, int]] = (),
) -> DuckDBAdapter:
    """A CDM with one cohort row per person, all with index date 2015-06-01.

    Args:
        people: (year of birth, gender concept) of person i, who has row i.
        eras: Condition eras.
        ancestors: (ancestor, descendant) rows of ``concept_ancestor``.
        concepts: (concept id, vocabulary, code, invalid reason) rows of ``concept``.
        maps_to: (source concept, target concept) 'Maps to' rows of ``concept_relationship``.
    """
    connection = duckdb.connect()
    n = len(people)
    _table(
        connection,
        "cohort_rows",
        {
            "row_id": pa.array(range(n), pa.int64()),
            "person_id": pa.array(range(n), pa.int64()),
            "index_date": pa.array([BASE] * n, pa.date32()),
        },
    )
    _table(
        connection,
        "person",
        {
            "person_id": pa.array(range(n), pa.int64()),
            "year_of_birth": pa.array([p[0] for p in people], pa.int64()),
            "gender_concept_id": pa.array([p[1] for p in people], pa.int64()),
        },
    )
    _table(
        connection,
        "condition_era",
        {
            "person_id": pa.array([e[0] for e in eras], pa.int64()),
            "condition_concept_id": pa.array([e[1] for e in eras], pa.int64()),
            "condition_era_start_date": pa.array(
                [BASE + timedelta(days=e[2]) for e in eras], pa.date32()
            ),
            "condition_era_end_date": pa.array(
                [BASE + timedelta(days=e[3]) for e in eras], pa.date32()
            ),
        },
    )
    _table(
        connection,
        "concept_ancestor",
        {
            "ancestor_concept_id": pa.array([a for a, _ in ancestors], pa.int64()),
            "descendant_concept_id": pa.array([d for _, d in ancestors], pa.int64()),
        },
    )
    _table(
        connection,
        "concept",
        {
            "concept_id": pa.array([c[0] for c in concepts], pa.int64()),
            "vocabulary_id": pa.array([c[1] for c in concepts], pa.string()),
            "concept_code": pa.array([c[2] for c in concepts], pa.string()),
            "invalid_reason": pa.array([c[3] for c in concepts], pa.string()),
        },
    )
    _table(
        connection,
        "concept_relationship",
        {
            "concept_id_1": pa.array([m[0] for m in maps_to], pa.int64()),
            "concept_id_2": pa.array([m[1] for m in maps_to], pa.int64()),
            "relationship_id": pa.array(["Maps to"] * len(maps_to), pa.string()),
        },
    )
    return DuckDBAdapter(connection)


def scores(adapter: DuckDBAdapter, analysis: RiskScore) -> dict[int, float]:
    """Return the score of each row that has one."""
    table = adapter.fetch_arrow(analysis.build_sql(CONTEXT)).to_pydict()
    assert set(table["covariate_key"]) <= {0}
    assert len(set(table["row_id"])) == len(table["row_id"]), "one row per entry"
    return {int(r): float(v) for r, v in zip(table["row_id"], table["value"], strict=True)}


def self_rows(*concepts: int) -> list[tuple[int, int]]:
    """``concept_ancestor`` rows that make each concept its own descendant."""
    return [(c, c) for c in concepts]


YOUNG = (1980, 8507)  # a man aged 35 on the index date


# Charlson ------------------------------------------------------------------------------


def test_charlson_scores_each_category_once_and_sums_the_weights() -> None:
    mi, chf, metastatic = 4329847, 316139, 432851
    cerebro_a, cerebro_b = 381591, 434056
    child = 99001  # a descendant of myocardial infarction
    eras = [
        (0, mi, -100, -90),
        (0, child, -50, -40),  # the same category again
        (0, mi, -30, -20),
        (1, chf, -10, -5),
        (1, metastatic, -10, -5),
        (2, cerebro_a, -10, -5),
        (2, cerebro_b, -10, -5),  # both ancestors of one category
    ]
    ancestors = [*self_rows(mi, chf, metastatic, cerebro_a, cerebro_b), (mi, child)]
    adapter = tiny_cdm([YOUNG] * 4, eras, ancestors=ancestors)
    # Person 3 has nothing and no row.
    assert scores(adapter, RiskScore(score="charlson")) == {0: 1.0, 1: 7.0, 2: 1.0}


def test_charlson_weights_are_those_of_feature_extraction() -> None:
    weights = {name: weight for name, weight, _ in CHARLSON}
    assert sum(weights.values()) == 33
    assert weights["Metastatic solid tumor"] == 6
    assert weights["Moderate to severe liver disease"] == 3


@pytest.mark.parametrize(
    ("start", "end", "counts"),
    [
        (-400, -366, False),  # ends the day before the window starts
        (-400, -365, True),  # ends on the first day of the window
        (-1, 10, True),  # starts on the last day of the window
        (0, 10, False),  # starts the day after the window ends
    ],
)
@pytest.mark.parametrize("score", ["charlson", "chads2", "cha2ds2_vasc"])
def test_an_era_counts_when_it_overlaps_the_window(
    score: str, start: int, end: int, counts: bool
) -> None:
    chf = 316139  # congestive heart failure is in all three scores, with weight 1
    adapter = tiny_cdm([YOUNG], [(0, chf, start, end)], ancestors=self_rows(chf))
    result = scores(adapter, RiskScore(score=score, window=Window(-365, -1)))  # type: ignore[arg-type]
    assert result == ({0: 1.0} if counts else {})


def test_an_open_window_start_counts_all_history_before_the_end() -> None:
    chf = 316139
    adapter = tiny_cdm([YOUNG], [(0, chf, -5000, -4999)], ancestors=self_rows(chf))
    assert scores(adapter, RiskScore(score="charlson", window=Window(None, -1))) == {0: 1.0}
    assert scores(adapter, RiskScore(score="charlson", window=Window(-365, -1))) == {}


# CHADS2 --------------------------------------------------------------------------------


def test_chads2_scores_each_component_once_with_its_weight() -> None:
    chf, hypertension, diabetes = 316139, 316866, 201820
    stroke_a, stroke_b = 381591, 434056
    every = [chf, hypertension, diabetes, stroke_a, stroke_b]
    eras = [(0, c, -10, -5) for c in every] + [(0, chf, -100, -90)]
    eras += [(1, stroke_a, -10, -5), (1, stroke_b, -20, -15)]
    eras += [(2, hypertension, -10, -5)]
    adapter = tiny_cdm([(1940, 8507), YOUNG, YOUNG, YOUNG], eras, ancestors=self_rows(*every))
    # Person 0: 1 + 1 + 1 + 2 + age 75 = 6. Person 1: stroke once = 2.
    assert scores(adapter, RiskScore(score="chads2")) == {0: 6.0, 1: 2.0, 2: 1.0}
    assert sum(c.weight for c in CHADS2) + 1 == 6


@pytest.mark.parametrize(("year_of_birth", "points"), [(1940, 1), (1941, 0), (1900, 1), (1990, 0)])
def test_chads2_scores_age_75_or_over_from_the_year_of_birth(
    year_of_birth: int, points: int
) -> None:
    # Age is the year of the index date (2015) minus the year of birth; sex does not count.
    adapter = tiny_cdm([(year_of_birth, 8532)])
    expected = {0: float(points)} if points else {}
    assert scores(adapter, RiskScore(score="chads2")) == expected


def test_chads2_age_counts_whatever_the_window() -> None:
    adapter = tiny_cdm([(1930, 8507)])
    assert scores(adapter, RiskScore(score="chads2", window=Window(-30, -1))) == {0: 1.0}


# CHA2DS2-VASc --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("person", "points"),
    [
        ((1951, 8507), 0),  # 64
        ((1950, 8507), 1),  # 65
        ((1941, 8507), 1),  # 74
        ((1940, 8507), 2),  # 75
        ((1980, 8532), 1),  # a woman of 35
        ((1950, 8532), 2),
        ((1940, 8532), 3),
    ],
)
def test_cha2ds2_vasc_scores_age_bands_and_female_sex(person: tuple[int, int], points: int) -> None:
    adapter = tiny_cdm([person])
    expected = {0: float(points)} if points else {}
    assert scores(adapter, RiskScore(score="cha2ds2_vasc")) == expected


def test_cha2ds2_vasc_scores_each_component_once_with_its_weight() -> None:
    chf, hypertension, diabetes, stroke, vascular = 316139, 320128, 201820, 4043731, 312327
    every = [chf, hypertension, diabetes, stroke, vascular]
    eras = [(0, c, -10, -5) for c in every] + [(0, 4110192, -10, -5)]  # a second stroke concept
    adapter = tiny_cdm([(1940, 8532)], eras, ancestors=self_rows(*every, 4110192))
    # 1 + 1 + 1 + 2 + 1 for the conditions, 2 for age 75, 1 for female sex = 9.
    assert scores(adapter, RiskScore(score="cha2ds2_vasc")) == {0: 9.0}
    assert sum(c.weight for c in CHA2DS2_VASC) + 2 + 1 == 9


def test_cha2ds2_vasc_counts_listed_concepts_only_while_valid() -> None:
    # 318773 (heart failure) and 437312 (vascular) count as themselves, without a
    # concept_ancestor row, when the concept is valid.
    eras = [(0, 318773, -10, -5), (1, 318773, -10, -5), (2, 437312, -10, -5)]
    concepts = [
        (318773, "SNOMED", "a", None),
        (437312, "SNOMED", "b", None),
    ]
    valid = tiny_cdm([YOUNG] * 3, eras, concepts=concepts)
    assert scores(valid, RiskScore(score="cha2ds2_vasc")) == {0: 1.0, 1: 1.0, 2: 1.0}
    invalid = tiny_cdm(
        [YOUNG] * 3, eras, concepts=[(318773, "SNOMED", "a", "D"), (437312, "SNOMED", "b", "U")]
    )
    assert scores(invalid, RiskScore(score="cha2ds2_vasc")) == {}


def test_cha2ds2_vasc_leaves_out_the_excluded_descendants() -> None:
    hypertension, pregnancy_hypertension = 320128, 99101  # excluded below 197930
    diabetes, gestational = 201820, 99102  # excluded below 195771
    ancestors = [
        *self_rows(hypertension, diabetes, 197930, 195771),
        (hypertension, pregnancy_hypertension),
        (197930, pregnancy_hypertension),
        (diabetes, gestational),
        (195771, gestational),
    ]
    eras = [
        (0, pregnancy_hypertension, -10, -5),
        (0, gestational, -10, -5),
        (1, hypertension, -10, -5),
        (1, diabetes, -10, -5),
    ]
    adapter = tiny_cdm([YOUNG, YOUNG], eras, ancestors=ancestors)
    assert scores(adapter, RiskScore(score="cha2ds2_vasc")) == {1: 2.0}


def test_cha2ds2_vasc_exclusion_applies_only_to_its_own_component() -> None:
    # 197930 excludes from hypertension; the same concept is also a diabetes descendant.
    shared = 99201
    ancestors = [(320128, shared), (197930, shared), (201820, shared)]
    adapter = tiny_cdm([YOUNG], [(0, shared, -10, -5)], ancestors=ancestors)
    assert scores(adapter, RiskScore(score="cha2ds2_vasc")) == {0: 1.0}


# DCSI ----------------------------------------------------------------------------------


def _dcsi_cdm(codes: Sequence[str], people: int = 1, vocabulary: str = "ICD9CM") -> DuckDBAdapter:
    """Person 0 has one condition era for the SNOMED target of each ICD-9-CM code."""
    concepts: list[tuple[int, str, str, str | None]] = []
    maps_to = []
    eras: list[Era] = []
    for i, code in enumerate(codes):
        source, target = 1000 + i, 2000 + i
        concepts += [(source, vocabulary, code, None), (target, "SNOMED", f"s{i}", None)]
        maps_to.append((source, target))
        eras.append((0, target, -10, -5))
    return tiny_cdm([YOUNG] * people, eras, concepts=concepts, maps_to=maps_to)


@pytest.mark.parametrize(
    ("codes", "score"),
    [
        (["250.51"], 1.0),  # retinopathy 1
        (["361.01"], 2.0),  # retinopathy 2
        (["250.51", "361.01"], 2.0),  # the highest weight of a category counts once
        (["250.51", "362.01"], 1.0),
        (["250.51", "585.3", "440.21", "250.11"], 1.0 + 2 + 1 + 2),  # categories add up
        (["354.0"], 1.0),  # the start of FeatureExtraction's range '354.0' to '355.99'
        (["355.9"], 1.0),
        (["355"], 1.0),
        (["354"], 0.0),  # before '354.0'
        (["356.0"], 0.0),  # after '355.99'
        (["362.0"], 0.0),
        (["250.5"], 1.0),
        (["4250.5"], 0.0),  # a pattern matches the start of a code only
    ],
)
def test_dcsi_scores_the_highest_weight_of_each_category(codes: list[str], score: float) -> None:
    adapter = _dcsi_cdm(codes)
    expected = {0: score} if score else {}
    assert scores(adapter, RiskScore(score="dcsi")) == expected


def test_dcsi_reads_only_icd9cm_codes_mapped_to_snomed() -> None:
    assert scores(_dcsi_cdm(["250.51"], vocabulary="ICD10CM"), RiskScore(score="dcsi")) == {}


def test_dcsi_maximum_is_the_sum_of_each_category_maximum() -> None:
    best: dict[str, int] = {}
    for category, weight, _ in DCSI:
        best[category] = max(best.get(category, 0), weight)
    assert sum(best.values()) == 13
    codes = ["369.0", "585.1", "250.6", "431", "410.0", "785.4", "250.1"]
    assert scores(_dcsi_cdm(codes), RiskScore(score="dcsi")) == {0: 13.0}


# Identity ------------------------------------------------------------------------------


def test_the_score_is_part_of_the_analysis_identity_and_the_window_is_not() -> None:
    names = {
        analysis_identity(RiskScore(score=s))  # type: ignore[arg-type]
        for s in ("charlson", "chads2", "cha2ds2_vasc", "dcsi")
    }
    assert len(names) == 4
    assert analysis_identity(RiskScore(score="chads2")) == analysis_identity(
        RiskScore(score="chads2", window=Window(-365, 0), name="x")
    )


# Charlson against R on Eunomia ---------------------------------------------------------


def test_charlson_index_equals_feature_extraction(cdm: pg.CdmDatabase, tmp_path: Path) -> None:
    # R's fixtures were extracted with end day 0, so the window includes the index date.
    problem = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(3),
        time_at_risk=pg.TimeAtRisk(1, 365),
        first_entry_only=False,
        min_prior_observation=0,
        prior_outcome="keep",
    )
    covariates = Covariates([RiskScore(score="charlson", window=Window(None, 0))])
    data = pg.extract(problem, cdm, covariates=covariates, cache=tmp_path)

    population = data.population.to_pydict()
    entry = dict(
        zip(
            population["row_id"],
            zip(population["person_id"], population["index_date"], strict=True),
            strict=True,
        )
    )
    long = data.covariate_data.to_arrow().to_pydict()
    ours = {entry[row]: value for row, value in zip(long["row_id"], long["value"], strict=True)}

    cohorts = pq.read_table(FIXTURES / "plpdata_cohorts.parquet").to_pydict()
    r_entry = {
        int(row): (int(person), start.date() if hasattr(start, "date") else start)
        for row, person, start in zip(
            cohorts["rowId"], cohorts["subjectId"], cohorts["cohortStartDate"], strict=True
        )
    }
    r_covariates = pq.read_table(FIXTURES / "covariates.parquet").to_pydict()
    theirs = {
        r_entry[int(row)]: float(value)
        for row, covariate, value in zip(
            r_covariates["rowId"],
            r_covariates["covariateId"],
            r_covariates["covariateValue"],
            strict=True,
        )
        if int(covariate) == 1901
    }

    assert len(theirs) > 100
    assert ours == theirs
    assert data.covariate_data.reference.column("is_binary").to_pylist() == [False]
