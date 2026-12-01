"""Models built from published coefficients and points scores."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from prognos._data import Attrition
from prognos._errors import SpecError, is_int, is_number, message
from prognos.covariates import CohortPresence, CovariateAnalysis, Covariates, Demographics

if TYPE_CHECKING:
    import pyarrow as pa
    from numpy.typing import NDArray

    from prognos._model import DevelopmentSummary, Model

__all__ = [
    "CoefficientKey",
    "coefficients_link",
    "is_from_coefficients",
    "no_development",
    "resolve_coefficients",
    "resolve_defaults",
    "score_table",
]

CoefficientKey = str | tuple[str, int | str] | tuple[str, int, int] | tuple[str, int, int, str]
"""Key identifying one covariate in ``Model.from_coefficients``."""

_DEMOGRAPHIC_CHOICES = (
    "-1 or 'age' (age in years), -(100 + g) or 'age:<lo>-<hi>' (5-year age group), "
    "8507/'sex:male' or 8532/'sex:female' (sex), -(200 + m) or 'month:<m>' (index month), "
    "-year or 'year:<y>' (index year), or a race/ethnicity concept id or "
    "'race:<concept_id>' / 'ethnicity:<concept_id>'"
)


def is_from_coefficients(model: Model) -> bool:
    """Return whether ``model`` was built by `Model.from_coefficients`, not fitted."""
    from prognos.models import _FromCoefficients

    return isinstance(model.estimator, _FromCoefficients)


def coefficients_link(
    link: object,
    risk_by_score: Mapping[int, float] | None,
    baseline_hazard: Mapping[int, float] | None,
) -> Literal["logistic", "identity", "points", "cox"]:
    """Return how the weighted sum becomes a risk, or raise if the arguments disagree."""
    if link not in ("logistic", "identity", "cox"):
        raise SpecError(
            message(
                "Model.from_coefficients got an unknown link.",
                "The link turns the weighted sum into a risk.",
                "Pass link='logistic', 'identity' or 'cox'.",
                link,
            )
        )
    if risk_by_score is not None and link != "logistic":
        raise SpecError(
            message(
                f"Model.from_coefficients got risk_by_score with link={link!r}.",
                "A points score is turned into a risk by its table, so it has no other link.",
                "Leave link out when giving risk_by_score.",
                link,
            )
        )
    if link == "cox" and baseline_hazard is None:
        raise SpecError(
            message(
                "Model.from_coefficients got link='cox' without baseline_hazard.",
                "A Cox model gives a risk only together with its cumulative baseline hazard.",
                "Pass baseline_hazard={day: cumulative hazard, ...}.",
                baseline_hazard,
            )
        )
    if link != "cox" and baseline_hazard is not None:
        raise SpecError(
            message(
                f"Model.from_coefficients got baseline_hazard with link={link!r}.",
                "Only a Cox model uses a baseline hazard.",
                "Leave baseline_hazard out, or pass link='cox'.",
                link,
            )
        )
    if risk_by_score is not None:
        return "points"
    return "cox" if link == "cox" else "identity" if link == "identity" else "logistic"


def score_table(risk_by_score: Mapping[int, float] | None) -> list[tuple[float, float]]:
    """Return the ``(score, risk)`` pairs of a points score, sorted, or raise if invalid."""
    pairs = list(risk_by_score.items()) if isinstance(risk_by_score, Mapping) else []
    bad = [
        (score, risk)
        for score, risk in pairs
        if not is_int(score) or not is_number(risk) or not 0.0 <= float(risk) <= 1.0
    ]
    if not pairs or bad:
        raise SpecError(
            message(
                "Model.from_coefficients got an invalid risk_by_score.",
                "It maps each whole total score to a risk between 0 and 1.",
                "Pass a mapping such as {0: 0.004, 1: 0.009, 2: 0.07, 3: 0.11}.",
                bad or risk_by_score,
            )
        )
    return sorted((float(score), float(risk)) for score, risk in pairs)


def no_development() -> DevelopmentSummary:
    """Return the development summary of a model that was not developed here.

    No data: no source, no attrition steps, no entries, the outcome count unknown and an
    empty covariate summary. The zero entries are what prognos saw, not a claim about
    the publication's data.
    """
    import pyarrow as pa

    from prognos._model import DevelopmentSummary

    columns: dict[str, pa.DataType] = {
        "covariate_id": pa.int64(),
        "name": pa.string(),
        "analysis": pa.string(),
    }
    for suffix in ("", "_outcome", "_no_outcome"):
        columns[f"count{suffix}"] = pa.int64()
        columns[f"mean{suffix}"] = pa.float64()
        columns[f"sd{suffix}"] = pa.float64()
    return DevelopmentSummary(
        source=None,
        attrition=Attrition._create(()),
        n=0,
        n_outcomes=None,
        performance=None,
        covariate_summary=pa.schema(columns).empty_table(),
    )


def _analysis_named(covariates: Covariates, name: object, key: object) -> CovariateAnalysis:
    """Return the analysis a coefficient key names, by its name or its default label."""
    from prognos._db.covariates import analysis_label

    analyses = list(covariates.analyses)
    found = [a for a in analyses if a.name is not None and a.name == name]
    if not found:
        found = [a for a in analyses if a.name is None and analysis_label(a) == name]
    if len(found) == 1:
        return found[0]
    known = sorted({a.name if a.name is not None else analysis_label(a) for a in analyses})
    raise SpecError(
        message(
            f"The coefficient key {key!r} "
            + (
                "names an analysis that the covariates do not have."
                if not found
                else "names more than one analysis."
            ),
            "A key is the name of an analysis in covariates, or a pair of that name and a "
            "concept or cohort id; unnamed analyses go by their default label.",
            f"Use one of the analysis names {known}, or give the analyses distinct names.",
            key,
        )
    )


def _cohort_presence_key(
    analysis: CohortPresence, label: str, concept: int | str | None
) -> tuple[int, int | None, str] | str:
    """Resolve a subkey for a ``CohortPresence`` analysis."""
    cohorts = {int(c.id): c for c in analysis.cohorts if c.id is not None}
    if concept is None:
        if len(cohorts) != 1:
            return (
                f"the analysis gives one covariate per cohort ({len(cohorts)}), so the key "
                "must name the cohort: (analysis name, cohort id or cohort name)"
            )
        concept = next(iter(cohorts))
    if isinstance(concept, str):
        target = concept.strip()
        if not target:
            return "the cohort name is empty; pass a cohort id or non-empty cohort name"
        exact = [
            c for c in analysis.cohorts if c.id is not None and (c.name or "").strip() == target
        ]
        matches = exact or [
            c
            for c in analysis.cohorts
            if c.id is not None and (c.name or "").strip().casefold() == target.casefold()
        ]
        if not matches:
            known = sorted({c.name for c in analysis.cohorts if c.name})
            suffix = f" (named {known})" if known else ""
            return (
                f"the analysis has no cohort named {concept!r}; its cohorts are "
                f"{sorted(cohorts)}{suffix}"
            )
        if len(matches) > 1:
            return (
                f"multiple cohorts in this analysis match the name {concept!r}; "
                "use the integer cohort id instead"
            )
        cohort = matches[0]
        assert cohort.id is not None
        cid = int(cohort.id)
        return cid, None, f"{label}: {cohort.name or f'Cohort {cid}'}"
    if concept not in cohorts:
        return f"the analysis has no cohort {concept}; its cohorts are {sorted(cohorts)}"
    cohort = cohorts[concept]
    return concept, None, f"{label}: {cohort.name or f'Cohort {concept}'}"


def _demographic_string_key(analysis: Demographics, raw: str) -> tuple[int, int | None, str] | str:
    """Resolve a human-readable ``Demographics`` string subkey."""
    from prognos._db.covariates import AGE_YEARS_KEY, ATTRIBUTE_CODES

    token = raw.strip().casefold()
    if token == "age":
        if analysis.age != "years":
            return (
                "age is only produced when Demographics(age='years'); "
                "pass 'age:<lo>-<hi>' for groups"
            )
        return AGE_YEARS_KEY, None, "age in years"
    if token.startswith("age:"):
        match = re.fullmatch(r"age:\s*(\d+)\s*-\s*(\d+)", token)
        if match is None:
            return f"invalid age group key {raw!r}; use 'age:<lo>-<hi>' such as 'age:65-69'"
        lo, hi = int(match.group(1)), int(match.group(2))
        group = lo // 5
        if (
            analysis.age != "five_year_groups"
            or lo % 5 != 0
            or hi != lo + 4
            or not 0 <= group <= 99
        ):
            return (
                f"these settings do not give age group {raw!r}; "
                "Demographics(age='five_year_groups') uses 5-year bands like 'age:65-69' "
                "up to 495-499"
            )
        return -(100 + group), None, f"age group: {lo}-{hi}"
    if token in ("sex:male", "male"):
        if not analysis.sex:
            return f"sex is disabled on this Demographics analysis for key {raw!r}"
        return 8507, None, "sex = male"
    if token in ("sex:female", "female"):
        if not analysis.sex:
            return f"sex is disabled on this Demographics analysis for key {raw!r}"
        return 8532, None, "sex = female"
    if token.startswith("month:"):
        match = re.fullmatch(r"month:\s*(\d+)", token)
        month = int(match.group(1)) if match is not None else -1
        if not analysis.index_month or not 1 <= month <= 12:
            return f"these settings do not give index month {raw!r}; use 'month:1'..'month:12'"
        return -(200 + month), None, f"index month: {month}"
    if token.startswith("year:"):
        match = re.fullmatch(r"year:\s*(\d+)", token)
        year = int(match.group(1)) if match is not None else -1
        if not analysis.index_year or year < 1000:
            return f"these settings do not give index year {raw!r}; use 'year:<yyyy>' from 1000"
        return -year, None, f"index year: {year}"
    if token.startswith("race:"):
        match = re.fullmatch(r"race:\s*(\d+)", token)
        cid = int(match.group(1)) if match is not None else -1
        if not analysis.race or cid <= 0:
            return (
                f"these settings do not give race {raw!r}; enable race=True and pass "
                "'race:<concept_id>'"
            )
        return cid, ATTRIBUTE_CODES["race"], f"race = concept {cid}"
    if token.startswith("ethnicity:"):
        match = re.fullmatch(r"ethnicity:\s*(\d+)", token)
        cid = int(match.group(1)) if match is not None else -1
        if not analysis.ethnicity or cid <= 0:
            return (
                f"these settings do not give ethnicity {raw!r}; enable ethnicity=True and pass "
                "'ethnicity:<concept_id>'"
            )
        return cid, ATTRIBUTE_CODES["ethnicity"], f"ethnicity = concept {cid}"
    return f"unrecognised demographic key {raw!r}; the keys are {_DEMOGRAPHIC_CHOICES}"


def _demographic_key(
    analysis: Demographics, concept: int | str | None
) -> tuple[int, int | None, str] | str:
    """Return the key of one demographic covariate, as ``demographics_sql`` makes it."""
    from prognos._db.covariates import AGE_YEARS_KEY, ATTRIBUTE_CODES

    if concept is None:
        return (
            f"Demographics gives several covariates, so the key must name one: "
            f"{_DEMOGRAPHIC_CHOICES}"
        )
    if isinstance(concept, str):
        return _demographic_string_key(analysis, concept)
    if concept == AGE_YEARS_KEY and analysis.age == "years":
        return concept, None, "age in years"
    if -199 <= concept <= -100 and analysis.age == "five_year_groups":
        group = -concept - 100
        return concept, None, f"age group: {group * 5}-{group * 5 + 4}"
    if concept in (8507, 8532) and analysis.sex:
        return concept, None, "sex = female" if concept == 8532 else "sex = male"
    if -212 <= concept <= -201 and analysis.index_month:
        return concept, None, f"index month: {-concept - 200}"
    if concept <= -1000 and analysis.index_year:
        return concept, None, f"index year: {-concept}"
    if concept > 0 and analysis.race != analysis.ethnicity:
        attribute = "race" if analysis.race else "ethnicity"
        return concept, ATTRIBUTE_CODES[attribute], f"{attribute} = concept {concept}"
    if concept > 0 and analysis.race and analysis.ethnicity:
        return (
            "with both race and ethnicity on, an integer concept id alone does not say which "
            "of the two it is; pass 'race:<concept_id>' or 'ethnicity:<concept_id>'"
        )
    return f"these settings do not give the key {concept}; the keys are {_DEMOGRAPHIC_CHOICES}"


def _measurement_key(
    analysis: CovariateAnalysis,
    label: str,
    concept: int | str | None,
    unit: int | None,
    range_group: str | None,
) -> tuple[int, int | None, int | None, str] | str:
    """Resolve a key for a ``MeasurementValues`` analysis."""
    from prognos._db.covariates import RANGE_GROUPS
    from prognos.covariates import MeasurementValues

    assert isinstance(analysis, MeasurementValues)
    if unit is None or isinstance(concept, bool) or not isinstance(concept, int) or concept <= 0:
        if analysis.as_range_groups:
            return (
                "a range-group measurement covariate is also identified by its unit and range "
                "group: pass (analysis name, concept_id, unit_concept_id, "
                "'below' | 'within' | 'above'), using unit_concept_id=0 when unrecorded"
            )
        return (
            "a measurement covariate is also identified by its unit: pass "
            "(analysis name, concept_id, unit_concept_id), using unit_concept_id=0 when unrecorded"
        )
    concept_id = int(concept)
    if unit < 0:
        return "unit_concept_id must be a non-negative integer (use 0 for no unit)"
    if analysis.include_concepts and concept_id not in analysis.include_concepts:
        return (
            f"concept {concept_id} is not in MeasurementValues.include_concepts "
            f"({list(analysis.include_concepts)})"
        )
    unit_label = "no unit" if unit == 0 else f"unit {unit}"
    if analysis.as_range_groups:
        if range_group is None:
            return (
                "MeasurementValues(as_range_groups=True) needs a 4-tuple "
                "(analysis name, concept_id, unit_concept_id, 'below' | 'within' | 'above')"
            )
        token = range_group.strip().casefold()
        if token not in RANGE_GROUPS:
            return f"unknown range group {range_group!r}; use 'below', 'within' or 'above'"
        return (
            concept_id,
            int(unit),
            RANGE_GROUPS[token],
            f"{label}: concept {concept_id} ({unit_label}): {token} normal range",
        )
    if range_group is not None:
        return (
            "a range group was given, but as_range_groups is False; pass a 3-tuple "
            "(analysis name, concept_id, unit_concept_id)"
        )
    return concept_id, int(unit), None, f"{label}: concept {concept_id} ({unit_label})"


def _covariate_key(
    analysis: CovariateAnalysis,
    concept: int | str | None,
    unit: int | None = None,
    range_group: str | None = None,
) -> tuple[int, int | None, int | None, str] | str:
    """Return ``(covariate_key, unit_concept, value_concept, name)`` or an error reason.

    The returned fields match what the analysis' SQL query produces so that
    ``covariate_id(...)`` equals the id produced by extraction.
    """
    from prognos._db.covariates import analysis_label
    from prognos.covariates import (
        CohortPresence,
        ConceptCounts,
        Concepts,
        Demographics,
        Events,
        MeasurementValues,
        RiskScore,
    )

    label = analysis_label(analysis)
    if isinstance(analysis, MeasurementValues):
        return _measurement_key(analysis, label, concept, unit, range_group)
    if unit is not None or range_group is not None:
        return (
            "3- and 4-tuple keys with a unit (and range group) are only supported for "
            "MeasurementValues analyses; pass a name or (analysis name, subkey)"
        )
    if isinstance(analysis, CohortPresence):
        found_cohort = _cohort_presence_key(analysis, label, concept)
        if isinstance(found_cohort, str):
            return found_cohort
        return found_cohort[0], None, found_cohort[1], found_cohort[2]
    if isinstance(analysis, Demographics):
        found_demo = _demographic_key(analysis, concept)
        if isinstance(found_demo, str):
            return found_demo
        return found_demo[0], None, found_demo[1], found_demo[2]
    if isinstance(concept, str):
        return (
            f"string subkeys like {concept!r} are only supported for Demographics and "
            "CohortPresence analyses; pass an integer key"
        )
    if isinstance(analysis, RiskScore | ConceptCounts):
        if concept not in (None, 0):
            return "the analysis gives one covariate, with key 0; name it alone"
        return 0, None, None, label
    if isinstance(analysis, Concepts | Events):
        if concept is None:
            return (
                "the analysis gives one covariate per concept, so the key must name the "
                "concept: (analysis name, concept id)"
            )
        return concept, None, None, f"{label}: concept {concept}"
    if concept is None:
        return (
            "the analysis is not one of prognos' own, so how many covariates it gives is "
            "not known without a database; name the covariate: (analysis name, key)"
        )
    return concept, None, None, f"{label}: {concept}"


def _parse_key(
    key: object,
) -> tuple[str, int | str | None, int | None, str | None]:
    """Parse a coefficient or default key into ``(analysis_name, concept, unit, range_group)``."""
    if isinstance(key, str):
        return key, None, None, None
    if isinstance(key, tuple):
        if (
            len(key) == 2
            and isinstance(key[0], str)
            and (is_int(key[1]) or isinstance(key[1], str))
        ):
            return key[0], key[1] if isinstance(key[1], str) else int(key[1]), None, None
        if len(key) == 3 and isinstance(key[0], str) and is_int(key[1]) and is_int(key[2]):
            return key[0], int(key[1]), int(key[2]), None
        if (
            len(key) == 4
            and isinstance(key[0], str)
            and is_int(key[1])
            and is_int(key[2])
            and isinstance(key[3], str)
        ):
            return key[0], int(key[1]), int(key[2]), key[3]
    raise SpecError(
        message(
            f"The coefficient key {key!r} is not a recognised covariate key.",
            "A key is the name of an analysis in covariates, a pair (analysis, subkey), "
            "or for MeasurementValues a 3-tuple (analysis, concept_id, unit_concept_id) "
            "or 4-tuple (analysis, concept_id, unit_concept_id, range_group).",
            "Pass keys such as 'heart failure', ('conditions', 316139), "
            "('Demographics', 'age'), or ('labs', 3038553, 9531).",
            key,
        )
    )


def _resolve_single_key(
    covariates: Covariates,
    key: object,
) -> tuple[int, dict[str, Any]]:
    """Resolve one key to ``(covariate_id, reference_row_dict)``."""
    from prognos._db.covariates import (
        _covariate_kind,
        _keyed_by_concept,
        analysis_identity,
        covariate_id,
    )

    name, concept, unit, range_group = _parse_key(key)
    analysis = _analysis_named(covariates, name, key)
    found = _covariate_key(analysis, concept, unit, range_group)
    if isinstance(found, str):
        raise SpecError(
            message(
                f"The coefficient key {key!r} does not name one covariate.",
                f"For the analysis {name!r}: {found}.",
                "Change the key to name exactly one covariate of the analysis.",
                key,
            )
        )
    covariate_key, unit_concept, value_concept, covariate_name = found
    if covariate_key in covariates.exclude_concepts and _keyed_by_concept(analysis):
        raise SpecError(
            message(
                f"The coefficient key {key!r} names a concept that the covariates exclude.",
                "Covariates.exclude_concepts excludes it, so no extraction gives its "
                "covariate and its coefficient would never apply.",
                "Remove the concept from exclude_concepts, or leave the key out.",
                {"key": key, "exclude_concepts": list(covariates.exclude_concepts)},
            )
        )
    identity = analysis_identity(analysis)
    window = analysis.window
    start = None if window is None else window.start
    end = None if window is None else window.end
    cid = covariate_id((identity, covariate_key, unit_concept, value_concept, start, end))
    is_binary, missing_means_zero = _covariate_kind(analysis, covariate_key)
    row: dict[str, Any] = {
        "covariate_id": cid,
        "name": covariate_name,
        "analysis": identity,
        "concept_id": covariate_key,
        "unit_concept_id": unit_concept,
        "value_concept_id": value_concept,
        "window_start": start,
        "window_end": end,
        "is_binary": is_binary,
        "missing_means_zero": missing_means_zero,
    }
    return cid, row


def resolve_coefficients(
    covariates: Covariates, coefficients: Mapping[CoefficientKey, float]
) -> tuple[pa.Table, NDArray[np.float64]]:
    """Return the covariate reference of the keys, sorted by id, and their weights.

    The ids are made by the extraction's own functions (``analysis_identity``,
    ``covariate_id``), so they equal the ids an extraction gives. A key whose concept is
    in ``covariates.exclude_concepts`` is refused; a descendant of an excluded concept
    (with ``exclude_descendants``) can only be known from the vocabulary, so it is not
    checked here and its coefficient applies to nobody.
    """
    import pyarrow as pa

    from prognos._db.covariates import reference_schema

    if not isinstance(coefficients, Mapping):
        raise SpecError(
            message(
                "Model.from_coefficients got coefficients that are not a mapping.",
                "They give the weight or points of each covariate by its key.",
                "Pass a dict such as {'heart failure': 1, ('conditions', 316139): 0.4}.",
                coefficients,
            )
        )
    rows: dict[int, dict[str, Any]] = {}
    weights: dict[int, float] = {}
    keys: dict[int, object] = {}
    for key, weight in coefficients.items():
        if not is_number(weight) or not math.isfinite(float(weight)):
            raise SpecError(
                message(
                    f"The coefficient of {key!r} is not a finite number.",
                    "Each coefficient is a weight or a number of points.",
                    "Pass a number.",
                    weight,
                )
            )
        cid, row = _resolve_single_key(covariates, key)
        if cid in rows:
            raise SpecError(
                message(
                    f"The coefficient keys {keys[cid]!r} and {key!r} name the same covariate.",
                    "Each covariate has one coefficient.",
                    "Give the coefficient once.",
                    (keys[cid], key),
                )
            )
        keys[cid] = key
        weights[cid] = float(weight)
        rows[cid] = row
    order = sorted(rows)
    reference = pa.Table.from_pylist([rows[i] for i in order], schema=reference_schema())
    return reference, np.asarray([weights[i] for i in order], dtype=np.float64)


def resolve_defaults(
    covariates: Covariates,
    reference: pa.Table,
    defaults: Mapping[CoefficientKey, float] | None,
    *,
    coefficients_by_id: Mapping[int, float] | None = None,
) -> dict[int, float]:
    """Validate and resolve missing-value defaults for ``Model.from_coefficients``.

    Defaults apply only to covariates present in ``coefficients`` whose absence does not
    mean zero (such as numeric ``MeasurementValues``). Zero defaults (or defaults on
    zero-weighted covariates) are equivalent to omitting the default and are dropped after
    validation so they do not affect specification hashes or R exportability.
    """
    if defaults is None:
        return {}
    if not isinstance(defaults, Mapping):
        raise SpecError(
            message(
                "Model.from_coefficients got defaults that are not a mapping.",
                "defaults maps covariate keys to fallback values used when a measurement is "
                "unrecorded.",
                "Pass a dict such as {('bmi', 3038553, 9531): 25.0}, or omit defaults.",
                defaults,
            )
        )
    by_id = {
        int(row["covariate_id"]): bool(row["missing_means_zero"])
        for row in reference.select(["covariate_id", "missing_means_zero"]).to_pylist()
    }
    resolved: dict[int, float] = {}
    seen_keys: dict[int, object] = {}
    for key, value in defaults.items():
        if not is_number(value) or not math.isfinite(float(value)):
            raise SpecError(
                message(
                    f"The default value for {key!r} is not a finite number.",
                    "Each default supplies the numeric value used when the covariate is absent.",
                    "Pass a finite float or int.",
                    value,
                )
            )
        cid, _ = _resolve_single_key(covariates, key)
        if cid not in by_id:
            raise SpecError(
                message(
                    f"Model.from_coefficients got a default for {key!r}, which is not in "
                    "coefficients.",
                    "Only covariates weighted by the model can carry a missing-value default.",
                    "Add the key to coefficients, or remove it from defaults.",
                    key,
                )
            )
        if by_id[cid]:
            raise SpecError(
                message(
                    f"Model.from_coefficients got a default for {key!r}, whose absence already "
                    "means 0.",
                    "defaults only applies to covariates whose absence is unknown (such as "
                    "numeric MeasurementValues).",
                    "Remove this key from defaults.",
                    key,
                )
            )
        if cid in seen_keys:
            raise SpecError(
                message(
                    f"The default keys {seen_keys[cid]!r} and {key!r} name the same covariate.",
                    "Each covariate can have only one missing-value default.",
                    "Give the default once.",
                    (seen_keys[cid], key),
                )
            )
        seen_keys[cid] = key
        val = float(value)
        if val != 0.0 and (coefficients_by_id is None or coefficients_by_id.get(cid, 0.0) != 0.0):
            resolved[cid] = val
    return resolved
