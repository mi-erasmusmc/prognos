"""The comorbidity scores against R FeatureExtraction 3.13.0 on Eunomia.

The reference is ``tests/fixtures/featureextraction/covariates.parquet``, made by
``make-fixtures.R`` for target cohort 1 with ``rowIdField = "subject_id"`` and every
window ending on day 0. FeatureExtraction writes CHADS2 and CHA2DS2-VASc with a row of
value 0 for an entry that scores nothing; prognos writes no row, which means 0 because
the scores have ``missing_means_zero``.
"""

from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq
import pytest

import prognos as pg
from prognos._db.covariates import analysis_identity
from prognos.covariates import Covariates, RiskScore, Window

FE_FIXTURES = Path(__file__).parent / "fixtures" / "featureextraction"

# FeatureExtraction's covariate id of each score: 1000 + analysis id.
FE_COVARIATE = {"charlson": 1901, "dcsi": 1902, "chads2": 1903, "cha2ds2_vasc": 1904}

pytestmark = pytest.mark.skipif(
    not (FE_FIXTURES / "covariates.parquet").exists(),
    reason="FeatureExtraction fixtures are missing: run make-fixtures.R in "
    "tests/fixtures/featureextraction",
)


@pytest.fixture
def scores(cdm: pg.CdmDatabase, tmp_path: Path) -> dict[str, dict[int, float]]:
    """prognos' value of each score per person in target cohort 1 (absent means 0)."""
    problem = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(3),
        time_at_risk=pg.TimeAtRisk(1, 365),
        first_entry_only=False,
        min_prior_observation=0,
        prior_outcome="keep",
    )
    analyses = [RiskScore(score=score, window=Window(None, 0)) for score in FE_COVARIATE]
    data = pg.extract(problem, cdm, covariates=Covariates(analyses), cache=tmp_path)
    population = data.population.to_pydict()
    person = dict(zip(population["row_id"], population["person_id"], strict=True))
    assert len(set(person.values())) == len(person), "cohort 1 has one entry per person"
    reference = data.covariate_data.reference.to_pydict()
    score_of = {
        cid: analysis
        for cid, analysis in zip(reference["covariate_id"], reference["analysis"], strict=True)
    }
    by_identity = {analysis_identity(a): a.score for a in analyses}
    result: dict[str, dict[int, float]] = {score: {} for score in FE_COVARIATE}
    result["population"] = {p: 0.0 for p in person.values()}
    long = data.covariate_data.to_arrow().to_pydict()
    for row, cid, value in zip(long["row_id"], long["covariate_id"], long["value"], strict=True):
        score = by_identity[score_of[cid]]
        assert person[row] not in result[score], "one value per entry and score"
        result[score][person[row]] = float(value)
    return result


def _feature_extraction(covariate: int) -> dict[int, float]:
    table = pq.read_table(FE_FIXTURES / "covariates.parquet").to_pydict()
    return {
        int(row): float(value)
        for row, cid, value in zip(
            table["row_id"], table["covariate_id"], table["covariate_value"], strict=True
        )
        if int(cid) == covariate
    }


@pytest.mark.parametrize("score", ["charlson", "chads2", "cha2ds2_vasc"])
def test_score_equals_feature_extraction(scores: dict[str, dict[int, float]], score: str) -> None:
    population = scores["population"]
    # prognos' population rules remove some of cohort 1's entries (time-at-risk outside
    # observation, incomplete follow-up); FeatureExtraction scores every entry.
    theirs = {p: v for p, v in _feature_extraction(FE_COVARIATE[score]).items() if p in population}
    ours = scores[score]
    assert len(population) > 500
    # The people FeatureExtraction scores above 0 are the people prognos has a row for, and
    # each value is the same.
    assert {p for p, v in theirs.items() if v != 0} == set(ours)
    assert all(v > 0 for v in ours.values())
    for p in population:
        assert ours.get(p, 0.0) == theirs.get(p, 0.0), p
    assert any(v > 0 for v in ours.values())


def test_feature_extraction_scores_every_entry_for_the_scores_with_age(
    scores: dict[str, dict[int, float]],
) -> None:
    # FeatureExtraction has a row (often 0) for every entry for the two scores with age, so
    # every person of prognos' population is compared above.
    for score in ("chads2", "cha2ds2_vasc"):
        theirs = _feature_extraction(FE_COVARIATE[score])
        assert set(scores["population"]) <= set(theirs)


def test_dcsi_gives_no_rows_like_feature_extraction(scores: dict[str, dict[int, float]]) -> None:
    # Eunomia's vocabulary has no ICD-9-CM codes that map to the DCSI's SNOMED concepts.
    assert _feature_extraction(FE_COVARIATE["dcsi"]) == {}
    assert scores["dcsi"] == {}
