"""SQL for the comorbidity scores of `RiskScore`.

Each score is ported from OHDSI/FeatureExtraction 3.13.0 (``CharlsonIndex.sql``,
``Chads2.sql``, ``Chads2Vasc.sql`` and ``Dcsi.sql``; Copyright Observational Health Data
Sciences and Informatics, Apache License 2.0), which is the reference for the
concept sets and the weights. The concept sets and weights are data in this module; each
score is one query. A score is one numeric covariate with ``covariate_key`` 0; a person
who scores nothing has no row (the analysis has ``missing_means_zero``, so an absent row
is the value 0). FeatureExtraction writes a row with the value 0 instead for CHADS2 and
CHA2DS2-VASc; the values are otherwise the same.

How the window is handled: a component counts when one of its condition eras overlaps
the window, as for `Concepts` with eras. With an open start
(``Window(None, end)``) that is FeatureExtraction's rule: the era starts on or before day
``end``. FeatureExtraction has no start day for these scores.

Age and sex: CHADS2 and CHA2DS2-VASc score age, and CHA2DS2-VASc also sex. As in
FeatureExtraction, age is the calendar year of the index date minus the year of birth in
the ``person`` table, and female is ``gender_concept_id`` 8532. These components are facts
on the index date, so the window does not apply to them.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, NamedTuple

from prognos._db.covariates import cohort_select_hint, overlaps_window
from prognos._db.dialect import Dialect, dialect_for

if TYPE_CHECKING:
    from prognos.covariates import RiskScore
    from prognos.extend import ExtractionContext

__all__ = [
    "CHA2DS2_VASC",
    "CHA2DS2_VASC_AGE",
    "CHA2DS2_VASC_FEMALE",
    "CHADS2",
    "CHADS2_AGE",
    "CHARLSON",
    "DCSI",
    "FEMALE_CONCEPT_ID",
    "ConceptComponent",
    "risk_score_sql",
]

FEMALE_CONCEPT_ID = 8532
"""The gender concept that CHA2DS2-VASc scores as female."""


class ConceptComponent(NamedTuple):
    """One component of a score: a set of condition concepts and the weight it adds.

    A person scores the weight once if they have a condition era of any concept in the
    set during the window. The set is every descendant of ``ancestors`` (each concept is
    its own descendant in ``concept_ancestor``), plus each of ``concepts`` that is valid
    (``invalid_reason`` is null), minus every descendant of ``excluded_ancestors``.
    """

    name: str
    weight: int
    ancestors: tuple[int, ...]
    concepts: tuple[int, ...] = ()
    excluded_ancestors: tuple[int, ...] = ()


# The Charlson comorbidity index in the Romano adaptation, as R FeatureExtraction defines it:
# (category, weight, ancestor concepts). A person scores a category's weight once if they
# have a condition era for any descendant of its ancestor concepts.
CHARLSON: tuple[tuple[str, int, tuple[int, ...]], ...] = (
    ("Myocardial infarction", 1, (4329847,)),
    ("Congestive heart failure", 1, (316139,)),
    ("Peripheral vascular disease", 1, (321052,)),
    ("Cerebrovascular disease", 1, (381591, 434056)),
    ("Dementia", 1, (4182210,)),
    ("Chronic pulmonary disease", 1, (4063381,)),
    ("Rheumatologic disease", 1, (257628, 134442, 80800, 80809, 256197, 255348)),
    ("Peptic ulcer disease", 1, (4247120,)),
    ("Mild liver disease", 1, (4064161, 4212540)),
    ("Diabetes (mild to moderate)", 1, (201820,)),
    ("Diabetes with chronic complications", 2, (443767, 442793)),
    ("Hemiplegia or paraplegia", 2, (192606, 374022)),
    ("Renal disease", 2, (4030518,)),
    ("Any malignancy", 2, (443392,)),
    ("Moderate to severe liver disease", 3, (4245975, 4029488, 192680, 24966)),
    ("Metastatic solid tumor", 6, (432851,)),
    ("AIDS", 6, (439727,)),
)

# CHADS2 (Chads2.sql): congestive heart failure, hypertension, age 75 or over, diabetes,
# stroke (2 points).
CHADS2: tuple[ConceptComponent, ...] = (
    ConceptComponent("Congestive heart failure", 1, (316139,)),
    ConceptComponent("Hypertension", 1, (316866,)),
    ConceptComponent("Diabetes", 1, (201820,)),
    ConceptComponent("Stroke", 2, (381591, 434056)),
)
CHADS2_AGE: tuple[tuple[int, int], ...] = ((75, 1),)
"""CHADS2's age points as (minimum age, weight); the first band that applies counts."""

# CHA2DS2-VASc (Chads2Vasc.sql): congestive heart failure, hypertension, age (1 point at 65,
# 2 at 75), diabetes, stroke (2 points), vascular disease, female sex.
CHA2DS2_VASC: tuple[ConceptComponent, ...] = (
    ConceptComponent(
        "Congestive heart failure",
        1,
        ancestors=(316139, 314378),
        concepts=(316139, 314378, 318773, 321319),
    ),
    ConceptComponent(
        "Hypertension", 1, ancestors=(320128, 442604, 201313), excluded_ancestors=(197930,)
    ),
    ConceptComponent(
        "Diabetes",
        1,
        ancestors=(201820, 442793),
        excluded_ancestors=(195771, 376112, 4174977, 4058243, 193323, 376979),
    ),
    ConceptComponent(
        "Stroke",
        2,
        ancestors=(4043731, 4110192, 375557, 4108356, 373503, 434656, 433505, 376714, 312337),
    ),
    ConceptComponent(
        "Vascular disease",
        1,
        ancestors=(
            312327, 43020432, 314962, 312939, 315288, 317309, 134380, 196438, 200138, 194393,
            319047, 40486130, 317003, 4313767, 321596,
        ),
        concepts=(
            312327, 43020432, 314962, 312939, 315288, 317309, 134380, 196438, 200138, 194393,
            319047, 40486130, 317003, 4313767, 321596, 317305, 321886, 314659, 321887, 437312,
            134057,
        ),
    ),
)  # fmt: skip
CHA2DS2_VASC_AGE: tuple[tuple[int, int], ...] = ((75, 2), (65, 1))
"""CHA2DS2-VASc's age points as (minimum age, weight); the first band that applies counts."""
CHA2DS2_VASC_FEMALE = 1
"""CHA2DS2-VASc's points for female sex."""

# The Diabetes Complications Severity Index (Dcsi.sql), defined on ICD-9-CM codes that map to
# SNOMED concepts ('Maps to' in concept_relationship): (category, weight, code patterns).
# A pattern is a SQL LIKE pattern on the ICD-9-CM code; a person scores, per category, the
# highest weight among their conditions. FeatureExtraction's one code range, '354.0' to
# '355.99' (Neuropathy), is written as the patterns '354.%' and '355%', which select the same
# ICD-9-CM codes without depending on the database's collation.
DCSI: tuple[tuple[str, int, tuple[str, ...]], ...] = (
    ("Retinopathy", 1, (
        "250.5%", "362.01", "362.1", "362.83", "362.53", "362.81", "362.82",
    )),
    ("Retinopathy", 2, ("361%", "369%", "362.02", "379.23")),
    ("Nephropathy", 1, (
        "250.4", "580", "581", "581.81", "582", "583", "580%", "581%", "582%", "583%",
    )),
    ("Nephropathy", 2, ("585", "586", "593.9", "585%", "586%", "593.9%")),
    ("Neuropathy", 1, (
        "356.9", "250.6", "358.1", "951.0", "951.1", "951.3", "713.5", "357.2", "596.54",
        "337.0", "337.1", "564.5", "536.3", "458.0", "354.%", "355%", "356.9%", "250.6%",
        "358.1%", "951.0%", "951.1%", "951.3%", "713.5%", "357.2%", "337.0%", "337.1%",
        "564.5%", "536.3%", "458.0%",
    )),
    ("Cerebrovascular", 1, ("435%",)),
    ("Cerebrovascular", 2, ("431", "433", "434", "436", "431%", "433%", "434%", "436%")),
    ("Cardiovascular", 1, ("440%", "411%", "413%", "414%", "429.2%")),
    ("Cardiovascular", 2, (
        "410%", "427.1%", "427.3%", "427.4%", "427.5%", "412%", "428%", "441%", "440.23",
        "440.24",
    )),
    ("Peripheral vascular disease", 1, ("250.7%", "442.3%", "892.1%", "443.9%", "443.81")),
    ("Peripheral vascular disease", 2, ("785.4%", "707.1%", "040.0%", "444.22")),
    ("Metabolic", 2, ("250.1%", "250.2%", "250.3%")),
)  # fmt: skip

_NAMES = {
    "charlson": "Charlson index (Romano adaptation)",
    "chads2": "CHADS2",
    "cha2ds2_vasc": "CHA2DS2-VASc",
    "dcsi": "Diabetes Complications Severity Index (DCSI)",
}


def risk_score_sql(analysis: RiskScore, context: ExtractionContext) -> str:
    """Return the query for `RiskScore`.

    The query returns one row per entry that scores more than 0: ``row_id``,
    ``covariate_key`` 0, ``covariate_name`` and the score in ``value``.
    """
    d = dialect_for(context.dialect)
    concept_set, components = _COMPONENTS[analysis.score](d, analysis, context)
    name = d.cast(d.literal(_NAMES[analysis.score]), "text")
    return (
        "WITH _cs AS (\n"
        "  SELECT DISTINCT category, weight, concept_id\n"
        f"  FROM (\n{concept_set}\n  ) _raw\n"
        ")\n"
        f"SELECT t.row_id AS row_id, {d.cast('0', 'bigint')} AS covariate_key,\n"
        f"  {name} AS covariate_name, {d.cast('SUM(t.weight)', 'real')} AS value\n"
        f"FROM (\n{components}\n) t\n"
        f"GROUP BY t.row_id"
    )


def _values(rows: Sequence[tuple[object, ...]]) -> list[list[str]]:
    return [[str(v) for v in row] for row in rows]


def _eras(
    d: Dialect, analysis: RiskScore, context: ExtractionContext, *, concept_cte: str = "_cs"
) -> str:
    """Return the distinct (row_id, category, weight) of the components each entry has."""
    condition = overlaps_window(
        d, "x.condition_era_start_date", "x.condition_era_end_date", analysis.window
    )
    hint = cohort_select_hint(context)
    # Deduplicate (row_id, condition_concept_id) on matching concepts before expanding categories.
    return (
        "  SELECT DISTINCT e.row_id AS row_id, s.category AS category, s.weight AS weight\n"
        "  FROM (\n"
        f"    SELECT {hint}DISTINCT c.row_id AS row_id, x.condition_concept_id AS concept_id\n"
        f"    FROM {context.cohort_table} c\n"
        f"    INNER JOIN {d.qualify(context.cdm_schema, 'condition_era')} x\n"
        "      ON x.person_id = c.person_id\n"
        f"    WHERE {condition}\n"
        f"      AND x.condition_concept_id IN (SELECT concept_id FROM {concept_cte})\n"
        "  ) e\n"
        f"  INNER JOIN {concept_cte} s ON s.concept_id = e.concept_id"
    )


def _concept_set(
    d: Dialect, context: ExtractionContext, components: tuple[ConceptComponent, ...]
) -> str:
    """Return a query of (category, weight, concept_id) for concept components."""
    ancestor = d.qualify(context.cdm_schema, "concept_ancestor")
    concept = d.qualify(context.cdm_schema, "concept")
    included = [
        (category, item.weight, a)
        for category, item in enumerate(components, start=1)
        for a in item.ancestors
    ]
    included_table = d.inline_values(
        "i", ("category", "weight", "ancestor_concept_id"), _values(included)
    )
    parts = [
        f"    SELECT i.category AS category, i.weight AS weight,\n"
        f"      ca.descendant_concept_id AS concept_id\n"
        f"    FROM {included_table}\n"
        f"    INNER JOIN {ancestor} ca ON ca.ancestor_concept_id = i.ancestor_concept_id"
    ]
    named = [
        (category, item.weight, k)
        for category, item in enumerate(components, start=1)
        for k in item.concepts
    ]
    if named:
        named_table = d.inline_values("n", ("category", "weight", "concept_id"), _values(named))
        parts.append(
            f"    SELECT n.category AS category, n.weight AS weight, k.concept_id AS concept_id\n"
            f"    FROM {named_table}\n"
            f"    INNER JOIN {concept} k\n"
            f"      ON k.concept_id = n.concept_id AND k.invalid_reason IS NULL"
        )
    union = "\n    UNION\n".join(parts)
    excluded = [
        (category, e)
        for category, item in enumerate(components, start=1)
        for e in item.excluded_ancestors
    ]
    if not excluded:
        return union
    excluded_table = d.inline_values("e", ("category", "ancestor_concept_id"), _values(excluded))
    return (
        f"    SELECT u.category AS category, u.weight AS weight, u.concept_id AS concept_id\n"
        f"    FROM (\n{union}\n    ) u\n"
        f"    WHERE NOT EXISTS (\n"
        f"      SELECT 1 FROM {excluded_table}\n"
        f"      INNER JOIN {ancestor} ea ON ea.ancestor_concept_id = e.ancestor_concept_id\n"
        f"      WHERE e.category = u.category AND ea.descendant_concept_id = u.concept_id\n"
        f"    )"
    )


def _age_sex(
    d: Dialect,
    context: ExtractionContext,
    bands: tuple[tuple[int, int], ...],
    female: int,
) -> str:
    """Return (row_id, category 0, weight) for entries whose age and sex score points."""
    age = f"({d.year('c.index_date')} - p.year_of_birth)"
    cases = " ".join(f"WHEN {age} >= {minimum} THEN {weight}" for minimum, weight in bands)
    weight = f"(CASE {cases} ELSE 0 END)"
    if female:
        weight += (
            f" + (CASE WHEN p.gender_concept_id = {FEMALE_CONCEPT_ID} THEN {female} ELSE 0 END)"
        )
    return (
        f"  SELECT c.row_id AS row_id, 0 AS category, {weight} AS weight\n"
        f"  FROM {context.cohort_table} c\n"
        f"  INNER JOIN {d.qualify(context.cdm_schema, 'person')} p ON p.person_id = c.person_id\n"
        f"  WHERE {weight} > 0"
    )


def _charlson(d: Dialect, analysis: RiskScore, context: ExtractionContext) -> tuple[str, str]:
    components = tuple(
        ConceptComponent(name, weight, ancestors) for name, weight, ancestors in CHARLSON
    )
    return _concept_set(d, context, components), _eras(d, analysis, context)


def _chads2(d: Dialect, analysis: RiskScore, context: ExtractionContext) -> tuple[str, str]:
    eras = _eras(d, analysis, context)
    return _concept_set(
        d, context, CHADS2
    ), f"{eras}\n  UNION ALL\n{_age_sex(d, context, CHADS2_AGE, 0)}"


def _cha2ds2_vasc(d: Dialect, analysis: RiskScore, context: ExtractionContext) -> tuple[str, str]:
    eras = _eras(d, analysis, context)
    age_sex = _age_sex(d, context, CHA2DS2_VASC_AGE, CHA2DS2_VASC_FEMALE)
    return _concept_set(d, context, CHA2DS2_VASC), f"{eras}\n  UNION ALL\n{age_sex}"


def _dcsi(d: Dialect, analysis: RiskScore, context: ExtractionContext) -> tuple[str, str]:
    # Each pattern row: (category, weight, LIKE pattern on the ICD-9-CM code).
    categories: dict[str, int] = {}
    for name, _, _ in DCSI:
        categories.setdefault(name, len(categories) + 1)
    rows = [
        (categories[name], weight, d.literal(pattern))
        for name, weight, patterns in DCSI
        for pattern in patterns
    ]
    relationship = d.qualify(context.cdm_schema, "concept_relationship")
    concept = d.qualify(context.cdm_schema, "concept")
    patterns_table = d.inline_values("m", ("category", "weight", "pattern"), _values(rows))
    concept_set = (
        f"    SELECT DISTINCT m.category AS category, m.weight AS weight,\n"
        f"      target.concept_id AS concept_id\n"
        f"    FROM {relationship} cr\n"
        f"    INNER JOIN {concept} source ON source.concept_id = cr.concept_id_1\n"
        f"    INNER JOIN {concept} target ON target.concept_id = cr.concept_id_2\n"
        f"    INNER JOIN {patterns_table}\n"
        f"      ON source.concept_code LIKE m.pattern\n"
        f"    WHERE source.vocabulary_id = 'ICD9CM' AND target.vocabulary_id = 'SNOMED'\n"
        f"      AND cr.relationship_id = 'Maps to'"
    )
    # Per entry and category the highest weight counts, then the categories are summed.
    eras = _eras(d, analysis, context)
    body = (
        f"  SELECT e.row_id AS row_id, e.category AS category, MAX(e.weight) AS weight\n"
        f"  FROM (\n{eras}\n  ) e\n"
        f"  GROUP BY e.row_id, e.category"
    )
    return concept_set, body


_COMPONENTS: dict[str, Callable[[Dialect, RiskScore, ExtractionContext], tuple[str, str]]] = {
    "charlson": _charlson,
    "chads2": _chads2,
    "cha2ds2_vasc": _cha2ds2_vasc,
    "dcsi": _dcsi,
}
