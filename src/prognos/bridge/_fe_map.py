"""Mapping between R FeatureExtraction analyses/IDs and prognos covariates.

FeatureExtraction encodes each covariate as a 64-bit integer whose low three digits
are ``analysisId`` (1..999). prognos identifies each covariate by the 63-bit SHA-256
hash of its structured key ``(analysis_identity, concept_id, unit_concept_id,
value_concept_id, window_start, window_end)``.

This module translates both ways:

- FE ``covariateSettings`` JSON or ``analysis_ref`` tables -> prognos `Covariates`
  plus a per-``analysisId`` mapping table for translating FE ``covariateId`` integers to
  prognos ``covariate_id`` hashes and reference rows.
- prognos `Covariates` and reference rows -> FE ``covariateSettings`` JSON and
  FE ``covariateId`` integers (for `export_model`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, cast

from prognos._db.covariates import (
    AGE_YEARS_KEY,
    ATTRIBUTE_CODES,
    RANGE_GROUPS,
    _covariate_kind,
    analysis_identity,
    analysis_label,
    covariate_id,
)
from prognos._errors import DataError, message
from prognos._problem import Cohort
from prognos.covariates import (
    CohortPresence,
    ConceptCounts,
    Concepts,
    CovariateAnalysis,
    Covariates,
    Demographics,
    Domain,
    MeasurementValues,
    RiskScore,
    Window,
)

__all__ = [
    "DEFAULT_DAYS",
    "FeAnalysisSpec",
    "FeCovariateMapping",
    "MappedCovariate",
    "fe_settings_to_prognos",
    "map_fe_analysis_ref",
    "map_fe_covariate_id",
    "prognos_covariate_to_fe",
    "prognos_to_fe_settings",
]

DEFAULT_DAYS: dict[str, int] = {
    "longTermStartDays": -365,
    "mediumTermStartDays": -180,
    "shortTermStartDays": -30,
    "endDays": 0,
}

_WindowSlot = Literal["none", "any", "long", "medium", "short", "overlap"]
_Kind = Literal[
    "demo_gender",
    "demo_age",
    "demo_age_group",
    "demo_race",
    "demo_ethnicity",
    "demo_year",
    "demo_month",
    "concepts",
    "meas_value",
    "meas_range",
    "risk_score",
    "concept_counts",
    "cohort",
]

_FE_RANGE_TO_PROGNOS: dict[int, int] = {
    1: RANGE_GROUPS["below"],
    2: RANGE_GROUPS["within"],
    3: RANGE_GROUPS["above"],
}
_PROGNOS_RANGE_TO_FE: dict[int, int] = {v: k for k, v in _FE_RANGE_TO_PROGNOS.items()}

_SCORE_NAME = Literal["charlson", "chads2", "cha2ds2_vasc", "dcsi"]


@dataclass(frozen=True, slots=True)
class FeAnalysisSpec:
    """Metadata for one prespecified FeatureExtraction analysis."""

    analysis_id: int
    fe_name: str
    kind: _Kind
    window_slot: _WindowSlot = "none"
    domain: Domain | None = None
    eras: bool = False
    ancestors: bool = False
    score: _SCORE_NAME | None = None
    cohort_id_stride: int = 1000


def _build_fe_table() -> dict[int, FeAnalysisSpec]:
    specs: list[FeAnalysisSpec] = [
        FeAnalysisSpec(1, "DemographicsGender", "demo_gender"),
        FeAnalysisSpec(2, "DemographicsAge", "demo_age"),
        FeAnalysisSpec(3, "DemographicsAgeGroup", "demo_age_group"),
        FeAnalysisSpec(4, "DemographicsRace", "demo_race"),
        FeAnalysisSpec(5, "DemographicsEthnicity", "demo_ethnicity"),
        FeAnalysisSpec(6, "DemographicsIndexYear", "demo_year"),
        FeAnalysisSpec(7, "DemographicsIndexMonth", "demo_month"),
        # Condition occurrences (101-104)
        FeAnalysisSpec(101, "ConditionOccurrenceAnyTimePrior", "concepts", "any", "condition"),
        FeAnalysisSpec(102, "ConditionOccurrenceLongTerm", "concepts", "long", "condition"),
        FeAnalysisSpec(103, "ConditionOccurrenceMediumTerm", "concepts", "medium", "condition"),
        FeAnalysisSpec(104, "ConditionOccurrenceShortTerm", "concepts", "short", "condition"),
        # Condition eras (201-205)
        FeAnalysisSpec(201, "ConditionEraAnyTimePrior", "concepts", "any", "condition", True),
        FeAnalysisSpec(202, "ConditionEraLongTerm", "concepts", "long", "condition", True),
        FeAnalysisSpec(203, "ConditionEraMediumTerm", "concepts", "medium", "condition", True),
        FeAnalysisSpec(204, "ConditionEraShortTerm", "concepts", "short", "condition", True),
        FeAnalysisSpec(205, "ConditionEraOverlapping", "concepts", "overlap", "condition", True),
        # Condition group eras (209-213)
        FeAnalysisSpec(
            209, "ConditionGroupEraAnyTimePrior", "concepts", "any", "condition", True, True
        ),
        FeAnalysisSpec(
            210, "ConditionGroupEraLongTerm", "concepts", "long", "condition", True, True
        ),
        FeAnalysisSpec(
            211, "ConditionGroupEraMediumTerm", "concepts", "medium", "condition", True, True
        ),
        FeAnalysisSpec(
            212, "ConditionGroupEraShortTerm", "concepts", "short", "condition", True, True
        ),
        FeAnalysisSpec(
            213, "ConditionGroupEraOverlapping", "concepts", "overlap", "condition", True, True
        ),
        # Drug exposures (301-304)
        FeAnalysisSpec(301, "DrugExposureAnyTimePrior", "concepts", "any", "drug"),
        FeAnalysisSpec(302, "DrugExposureLongTerm", "concepts", "long", "drug"),
        FeAnalysisSpec(303, "DrugExposureMediumTerm", "concepts", "medium", "drug"),
        FeAnalysisSpec(304, "DrugExposureShortTerm", "concepts", "short", "drug"),
        # Drug eras (401-405)
        FeAnalysisSpec(401, "DrugEraAnyTimePrior", "concepts", "any", "drug", True),
        FeAnalysisSpec(402, "DrugEraLongTerm", "concepts", "long", "drug", True),
        FeAnalysisSpec(403, "DrugEraMediumTerm", "concepts", "medium", "drug", True),
        FeAnalysisSpec(404, "DrugEraShortTerm", "concepts", "short", "drug", True),
        FeAnalysisSpec(405, "DrugEraOverlapping", "concepts", "overlap", "drug", True),
        # Drug group eras (409-413)
        FeAnalysisSpec(409, "DrugGroupEraAnyTimePrior", "concepts", "any", "drug", True, True),
        FeAnalysisSpec(410, "DrugGroupEraLongTerm", "concepts", "long", "drug", True, True),
        FeAnalysisSpec(411, "DrugGroupEraMediumTerm", "concepts", "medium", "drug", True, True),
        FeAnalysisSpec(412, "DrugGroupEraShortTerm", "concepts", "short", "drug", True, True),
        FeAnalysisSpec(413, "DrugGroupEraOverlapping", "concepts", "overlap", "drug", True, True),
        # Procedure occurrences (501-504)
        FeAnalysisSpec(501, "ProcedureOccurrenceAnyTimePrior", "concepts", "any", "procedure"),
        FeAnalysisSpec(502, "ProcedureOccurrenceLongTerm", "concepts", "long", "procedure"),
        FeAnalysisSpec(503, "ProcedureOccurrenceMediumTerm", "concepts", "medium", "procedure"),
        FeAnalysisSpec(504, "ProcedureOccurrenceShortTerm", "concepts", "short", "procedure"),
        # Device exposures (601-604)
        FeAnalysisSpec(601, "DeviceExposureAnyTimePrior", "concepts", "any", "device"),
        FeAnalysisSpec(602, "DeviceExposureLongTerm", "concepts", "long", "device"),
        FeAnalysisSpec(603, "DeviceExposureMediumTerm", "concepts", "medium", "device"),
        FeAnalysisSpec(604, "DeviceExposureShortTerm", "concepts", "short", "device"),
        # Measurement presence (701-704)
        FeAnalysisSpec(701, "MeasurementAnyTimePrior", "concepts", "any", "measurement"),
        FeAnalysisSpec(702, "MeasurementLongTerm", "concepts", "long", "measurement"),
        FeAnalysisSpec(703, "MeasurementMediumTerm", "concepts", "medium", "measurement"),
        FeAnalysisSpec(704, "MeasurementShortTerm", "concepts", "short", "measurement"),
        # Measurement values (705-708)
        FeAnalysisSpec(705, "MeasurementValueAnyTimePrior", "meas_value", "any", "measurement"),
        FeAnalysisSpec(706, "MeasurementValueLongTerm", "meas_value", "long", "measurement"),
        FeAnalysisSpec(707, "MeasurementValueMediumTerm", "meas_value", "medium", "measurement"),
        FeAnalysisSpec(708, "MeasurementValueShortTerm", "meas_value", "short", "measurement"),
        # Measurement range groups (709-712)
        FeAnalysisSpec(
            709, "MeasurementRangeGroupAnyTimePrior", "meas_range", "any", "measurement"
        ),
        FeAnalysisSpec(710, "MeasurementRangeGroupLongTerm", "meas_range", "long", "measurement"),
        FeAnalysisSpec(
            711, "MeasurementRangeGroupMediumTerm", "meas_range", "medium", "measurement"
        ),
        FeAnalysisSpec(712, "MeasurementRangeGroupShortTerm", "meas_range", "short", "measurement"),
        # Observation presence (801-804)
        FeAnalysisSpec(801, "ObservationAnyTimePrior", "concepts", "any", "observation"),
        FeAnalysisSpec(802, "ObservationLongTerm", "concepts", "long", "observation"),
        FeAnalysisSpec(803, "ObservationMediumTerm", "concepts", "medium", "observation"),
        FeAnalysisSpec(804, "ObservationShortTerm", "concepts", "short", "observation"),
        # Risk scores (901-904)
        FeAnalysisSpec(901, "CharlsonIndex", "risk_score", "any", score="charlson"),
        FeAnalysisSpec(902, "Dcsi", "risk_score", "any", score="dcsi"),
        FeAnalysisSpec(903, "Chads2", "risk_score", "any", score="chads2"),
        FeAnalysisSpec(904, "Chads2Vasc", "risk_score", "any", score="cha2ds2_vasc"),
        # Concept counts (905-922)
        FeAnalysisSpec(
            905, "DistinctConditionCountLongTerm", "concept_counts", "long", "condition"
        ),
        FeAnalysisSpec(
            906, "DistinctConditionCountMediumTerm", "concept_counts", "medium", "condition"
        ),
        FeAnalysisSpec(
            907, "DistinctConditionCountShortTerm", "concept_counts", "short", "condition"
        ),
        FeAnalysisSpec(908, "DistinctIngredientCountLongTerm", "concept_counts", "long", "drug"),
        FeAnalysisSpec(
            909, "DistinctIngredientCountMediumTerm", "concept_counts", "medium", "drug"
        ),
        FeAnalysisSpec(910, "DistinctIngredientCountShortTerm", "concept_counts", "short", "drug"),
        FeAnalysisSpec(
            911, "DistinctProcedureCountLongTerm", "concept_counts", "long", "procedure"
        ),
        FeAnalysisSpec(
            912, "DistinctProcedureCountMediumTerm", "concept_counts", "medium", "procedure"
        ),
        FeAnalysisSpec(
            913, "DistinctProcedureCountShortTerm", "concept_counts", "short", "procedure"
        ),
        FeAnalysisSpec(
            914, "DistinctMeasurementCountLongTerm", "concept_counts", "long", "measurement"
        ),
        FeAnalysisSpec(
            915, "DistinctMeasurementCountMediumTerm", "concept_counts", "medium", "measurement"
        ),
        FeAnalysisSpec(
            916, "DistinctMeasurementCountShortTerm", "concept_counts", "short", "measurement"
        ),
        FeAnalysisSpec(
            917, "DistinctObservationCountLongTerm", "concept_counts", "long", "observation"
        ),
        FeAnalysisSpec(
            918, "DistinctObservationCountMediumTerm", "concept_counts", "medium", "observation"
        ),
        FeAnalysisSpec(
            919, "DistinctObservationCountShortTerm", "concept_counts", "short", "observation"
        ),
        FeAnalysisSpec(920, "VisitCountLongTerm", "concept_counts", "long", "visit"),
        FeAnalysisSpec(921, "VisitCountMediumTerm", "concept_counts", "medium", "visit"),
        FeAnalysisSpec(922, "VisitCountShortTerm", "concept_counts", "short", "visit"),
    ]
    return {spec.analysis_id: spec for spec in specs}


FE_SPECS_BY_ID: dict[int, FeAnalysisSpec] = _build_fe_table()
FE_SPECS_BY_NAME: dict[str, FeAnalysisSpec] = {
    spec.fe_name: spec for spec in FE_SPECS_BY_ID.values()
}

# Known FeatureExtraction flags that have no prognos equivalent.
_UNMAPPED_FE_NAMES: frozenset[str] = frozenset(
    {
        "DemographicsPriorObservationTime",
        "DemographicsPostObservationTime",
        "DemographicsTimeInCohort",
        "DemographicsIndexYearMonth",
        "CareSiteId",
        "ConditionOccurrencePrimaryInpatientAnyTimePrior",
        "ConditionOccurrencePrimaryInpatientLongTerm",
        "ConditionOccurrencePrimaryInpatientMediumTerm",
        "ConditionOccurrencePrimaryInpatientShortTerm",
        "ConditionEraStartLongTerm",
        "ConditionEraStartMediumTerm",
        "ConditionEraStartShortTerm",
        "ConditionGroupEraStartLongTerm",
        "ConditionGroupEraStartMediumTerm",
        "ConditionGroupEraStartShortTerm",
        "DrugEraStartLongTerm",
        "DrugEraStartMediumTerm",
        "DrugEraStartShortTerm",
        "DrugGroupEraStartLongTerm",
        "DrugGroupEraStartMediumTerm",
        "DrugGroupEraStartShortTerm",
        "MeasurementValueAsConceptAnyTimePrior",
        "MeasurementValueAsConceptLongTerm",
        "MeasurementValueAsConceptMediumTerm",
        "MeasurementValueAsConceptShortTerm",
        "ObservationValueAsConceptAnyTimePrior",
        "ObservationValueAsConceptLongTerm",
        "ObservationValueAsConceptMediumTerm",
        "ObservationValueAsConceptShortTerm",
        "ObservationValueAnyTimePrior",
        "ObservationValueLongTerm",
        "ObservationValueMediumTerm",
        "ObservationValueShortTerm",
        "VisitConceptCountLongTerm",
        "VisitConceptCountMediumTerm",
        "VisitConceptCountShortTerm",
        "Hfrs",
    }
)

_METADATA_KEYS: frozenset[str] = frozenset(
    {
        "temporal",
        "temporalSequence",
        "includedCovariateConceptIds",
        "includedCovariateIds",
        "addDescendantsToInclude",
        "excludedCovariateConceptIds",
        "addDescendantsToExclude",
        "shortTermStartDays",
        "mediumTermStartDays",
        "longTermStartDays",
        "endDays",
        "attr_class",
        "attr_fun",
        "attr_names",
    }
)


@dataclass(frozen=True, slots=True)
class MappedAnalysisEntry:
    """Binding of one FE ``analysisId`` to its prognos analysis instance."""

    analysis_id: int
    spec: FeAnalysisSpec
    analysis: CovariateAnalysis


@dataclass(frozen=True, slots=True)
class FeCovariateMapping:
    """Result of translating FE settings or ``analysis_ref`` to prognos."""

    covariates: Covariates
    by_analysis_id: dict[int, MappedAnalysisEntry]
    dropped: tuple[str, ...]
    transferred: tuple[str, ...]
    by_covariate_id: dict[int, tuple[MappedAnalysisEntry, int]] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class MappedCovariate:
    """One FE covariate decoded into its prognos reference row."""

    covariate_id: int
    name: str
    analysis: str
    concept_id: int
    unit_concept_id: int | None
    value_concept_id: int | None
    window_start: int | None
    window_end: int | None
    is_binary: bool
    missing_means_zero: bool

    def to_ref_dict(self) -> dict[str, object]:
        """Return a row dict matching ``reference_schema()``."""
        return {
            "covariate_id": self.covariate_id,
            "name": self.name,
            "analysis": self.analysis,
            "concept_id": self.concept_id,
            "unit_concept_id": self.unit_concept_id,
            "value_concept_id": self.value_concept_id,
            "window_start": self.window_start,
            "window_end": self.window_end,
            "is_binary": self.is_binary,
            "missing_means_zero": self.missing_means_zero,
        }


def _unwrap_scalar(value: object) -> object:
    """Unwrap R JSON 1-element lists when present."""
    if isinstance(value, list) and len(value) == 1:
        return value[0]
    return value


def _as_int_or_none(value: object) -> int | None:
    value = _unwrap_scalar(value)
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if value != value:  # NaN
            return None
        return int(value)
    return None


def _as_int_list(value: object) -> list[int]:
    if value is None:
        return []
    if isinstance(value, int) and not isinstance(value, bool):
        return [value]
    if isinstance(value, float) and value == value:
        return [int(value)]
    if isinstance(value, list | tuple):
        out: list[int] = []
        for item in value:
            iv = _as_int_or_none(item)
            if iv is not None:
                out.append(iv)
        return out
    return []


def _window_for_slot(
    slot: _WindowSlot,
    days: Mapping[str, int],
) -> Window | None:
    end = days.get("endDays", 0)
    if slot == "none":
        return None
    if slot == "any":
        return Window(None, end)
    if slot == "long":
        return Window(days.get("longTermStartDays", -365), end)
    if slot == "medium":
        return Window(days.get("mediumTermStartDays", -180), end)
    if slot == "short":
        return Window(days.get("shortTermStartDays", -30), end)
    if slot == "overlap":
        return Window(end, end)
    return None


def _make_analysis(
    spec: FeAnalysisSpec,
    window: Window | None,
    *,
    allow_index_day: bool,
) -> CovariateAnalysis:
    use_allow = allow_index_day and window is not None and window.end == 0
    if spec.kind == "concepts":
        assert spec.domain is not None and window is not None
        return Concepts(
            domain=spec.domain,
            window=window,
            eras=spec.eras,
            ancestors=spec.ancestors,
            allow_index_day=use_allow,
        )
    if spec.kind == "meas_value":
        assert window is not None
        return MeasurementValues(
            window=window, aggregate="last", as_range_groups=False, allow_index_day=use_allow
        )
    if spec.kind == "meas_range":
        assert window is not None
        return MeasurementValues(
            window=window, aggregate="last", as_range_groups=True, allow_index_day=use_allow
        )
    if spec.kind == "risk_score":
        assert spec.score is not None and window is not None
        return RiskScore(score=spec.score, window=window, allow_index_day=use_allow)
    if spec.kind == "concept_counts":
        assert spec.domain is not None and window is not None
        return ConceptCounts(domain=spec.domain, window=window, allow_index_day=use_allow)
    raise DataError(
        message(
            f"Unsupported FeatureExtraction analysis {spec.fe_name}.",
            "This analysis cannot be converted directly.",
            "Remove it from the covariate settings.",
            spec.analysis_id,
        )
    )


def _assemble_demographics(
    demo_ids: set[int],
) -> tuple[list[Demographics], dict[int, Demographics]]:
    """Build canonical ``Demographics`` analysis(es) from active FE demographic analysis IDs."""
    if not demo_ids:
        return [], {}
    has_age_group = 3 in demo_ids
    has_age_years = 2 in demo_ids
    age_mode: Literal["five_year_groups", "years", "none"] = (
        "five_year_groups" if has_age_group else ("years" if has_age_years else "none")
    )
    primary = Demographics(
        age=age_mode,
        sex=1 in demo_ids,
        race=4 in demo_ids,
        ethnicity=5 in demo_ids,
        index_year=6 in demo_ids,
        index_month=7 in demo_ids,
    )
    analyses = [primary]
    by_id: dict[int, Demographics] = {aid: primary for aid in demo_ids}
    if has_age_group and has_age_years:
        extra = Demographics(age="years", sex=False)
        analyses.append(extra)
        by_id[2] = extra
    return analyses, by_id


def _parse_cohort_setting(
    setting: Mapping[str, object],
    *,
    allow_index_day: bool,
) -> (
    tuple[Literal["drop"], str]
    | tuple[Literal["ok"], int, CohortPresence, FeAnalysisSpec, list[tuple[int, int]]]
    | None
):
    """Parse an FE/PLP cohort covariate settings dict into ``CohortPresence``."""
    fun = str(_unwrap_scalar(setting.get("attr_fun")) or "")
    is_plp_cohort = "getcohortcovariatedata" in fun.lower() or "cohortIds" in setting
    is_cohort = is_plp_cohort or (
        "cohort" in fun.lower()
        or "covariateCohortId" in setting
        or "covariateCohorts" in setting
        or "cohortId" in setting
    )
    if not is_cohort:
        return None
    aid = _as_int_or_none(setting.get("reportedAnalysisId"))
    if aid is None:
        aid = _as_int_or_none(setting.get("analysisId"))
    if aid is None:
        return ("drop", "Cohort covariate setting has missing analysisId")
    if (
        bool(_unwrap_scalar(setting.get("count")))
        or bool(_unwrap_scalar(setting.get("ageInteraction")))
        or bool(_unwrap_scalar(setting.get("lnAgeInteraction")))
    ):
        return (
            "drop",
            f"Cohort covariate setting {aid} (count/age interaction) is non-binary and has no "
            "prognos equivalent",
        )
    start_raw = _as_int_or_none(setting.get("startDay"))
    # FE/PLP use -9999 / -99999 as sentinel for any-time-prior in cohort covariate settings
    start = None if (start_raw is None or start_raw <= -9999) else start_raw
    end_val = (
        _as_int_or_none(setting.get("endDays"))
        if "endDays" in setting
        else _as_int_or_none(setting.get("endDay"))
    )
    end = 0 if end_val is None else end_val
    if end > 0:
        return (
            "drop",
            f"Cohort covariate setting {aid} has endDay={end} > 0 (post-index covariates are "
            "not allowed in prognos)",
        )
    window = Window(start, end)
    use_allow = allow_index_day and end == 0

    cohorts: list[Cohort] = []
    seen_cids: set[int] = set()
    if "covariateCohorts" in setting and isinstance(setting["covariateCohorts"], Mapping):
        df = cast("Mapping[str, object]", setting["covariateCohorts"])
        cids = _as_int_list(df.get("cohortId"))
        raw_names = df.get("cohortName")
        names = (
            [str(x) for x in raw_names]
            if isinstance(raw_names, list)
            else ([str(raw_names)] if isinstance(raw_names, str) else [])
        )
        for idx, cid in enumerate(cids):
            if cid < 0 or cid in seen_cids:
                continue
            seen_cids.add(cid)
            cname = names[idx] if idx < len(names) else None
            cohorts.append(Cohort(cid, name=cname))
    elif "cohortIds" in setting:
        cids = _as_int_list(setting.get("cohortIds"))
        cname_raw = _unwrap_scalar(setting.get("covariateName"))
        single_name = str(cname_raw) if isinstance(cname_raw, str) and cname_raw else None
        for cid in cids:
            if cid < 0 or cid in seen_cids:
                continue
            seen_cids.add(cid)
            cohorts.append(Cohort(cid, name=single_name if len(cids) == 1 else None))
    else:
        cid = _as_int_or_none(setting.get("covariateCohortId"))
        if cid is None:
            cid = _as_int_or_none(setting.get("cohortId"))
        if cid is not None and cid >= 0:
            cname_raw = _unwrap_scalar(setting.get("covariateName"))
            cohorts.append(
                Cohort(
                    cid, name=str(cname_raw) if isinstance(cname_raw, str) and cname_raw else None
                )
            )
    if not cohorts:
        return ("drop", f"Cohort covariate setting {aid} specifies no valid cohort id")
    stride = 100_000 if is_plp_cohort else 1000
    exact_cov_ids: list[tuple[int, int]] = []
    if len(cohorts) == 1 and cohorts[0].id is not None and "covariateId" in setting:
        explicit_cid = _as_int_or_none(setting.get("covariateId"))
        if explicit_cid is not None:
            exact_cov_ids.append((explicit_cid, int(cohorts[0].id)))
    analysis = CohortPresence(cohorts=cohorts, window=window, allow_index_day=use_allow)
    spec = FeAnalysisSpec(aid, f"CohortCovariate_{aid}", "cohort", cohort_id_stride=stride)
    return "ok", aid, analysis, spec, exact_cov_ids


def _dedupe_analyses(analyses: list[CovariateAnalysis]) -> list[CovariateAnalysis]:
    """Preserve order while removing identical analyses (merging CohortPresence on same window)."""
    seen_non_cohort: list[CovariateAnalysis] = []
    cohort_by_window: dict[tuple[Window, bool], list[Cohort]] = {}
    cohort_order: list[tuple[Window, bool]] = []
    for item in analyses:
        if isinstance(item, CohortPresence):
            key = (item.window, item.allow_index_day)
            if key not in cohort_by_window:
                cohort_by_window[key] = []
                cohort_order.append(key)
            existing_ids = {c.id for c in cohort_by_window[key]}
            for cohort in item.cohorts:
                if cohort.id not in existing_ids:
                    cohort_by_window[key].append(cohort)
                    existing_ids.add(cohort.id)
        elif item not in seen_non_cohort:
            seen_non_cohort.append(item)
    for key in cohort_order:
        window, allow_index_day = key
        seen_non_cohort.append(
            CohortPresence(
                cohorts=cohort_by_window[key],
                window=window,
                allow_index_day=allow_index_day,
            )
        )
    return seen_non_cohort


def _repoint_cohorts(
    deduped: Sequence[CovariateAnalysis],
    by_analysis_id: dict[int, MappedAnalysisEntry],
    by_covariate_id: dict[int, tuple[MappedAnalysisEntry, int]],
) -> None:
    merged_cohorts = {
        (a.window, a.allow_index_day): a for a in deduped if isinstance(a, CohortPresence)
    }
    for aid, entry in list(by_analysis_id.items()):
        if isinstance(entry.analysis, CohortPresence):
            merged = merged_cohorts[(entry.analysis.window, entry.analysis.allow_index_day)]
            by_analysis_id[aid] = MappedAnalysisEntry(aid, entry.spec, merged)
    for fe_cid, (entry, cohort_key) in list(by_covariate_id.items()):
        if isinstance(entry.analysis, CohortPresence):
            merged = merged_cohorts[(entry.analysis.window, entry.analysis.allow_index_day)]
            by_covariate_id[fe_cid] = (
                MappedAnalysisEntry(entry.analysis_id, entry.spec, merged),
                cohort_key,
            )


def fe_settings_to_prognos(
    raw_settings: object,
    *,
    allow_index_day: bool = False,
) -> FeCovariateMapping:
    """Translate R FeatureExtraction ``covariateSettings`` JSON to prognos ``Covariates``.

    Accepts either a single settings dict or a list of settings dicts (e.g., default
    settings combined with cohort-based settings).
    """
    if raw_settings is None:
        return FeCovariateMapping(
            covariates=Covariates(()),
            by_analysis_id={},
            dropped=("covariateSettings was null",),
            transferred=(),
        )
    settings_list: list[Mapping[str, object]]
    if isinstance(raw_settings, Mapping):
        settings_list = [cast("Mapping[str, object]", raw_settings)]
    elif isinstance(raw_settings, list):
        settings_list = [
            cast("Mapping[str, object]", item) for item in raw_settings if isinstance(item, Mapping)
        ]
    else:
        raise DataError(
            message(
                "covariateSettings has an unsupported format.",
                "Expected a FeatureExtraction settings object or list of objects.",
                "Provide valid FeatureExtraction covariateSettings JSON.",
                type(raw_settings).__name__,
            )
        )

    demo_ids: set[int] = set()
    by_analysis_id: dict[int, MappedAnalysisEntry] = {}
    by_covariate_id: dict[int, tuple[MappedAnalysisEntry, int]] = {}
    other_entries: list[tuple[int, MappedAnalysisEntry]] = []
    dropped: list[str] = []
    excluded_concepts: list[int] = []
    exclude_descendants = False

    for setting in settings_list:
        if setting.get("temporal") is True or setting.get("temporalSequence") is True:
            dropped.append("Temporal / temporalSequence FeatureExtraction settings")
            continue

        cohort_parsed = _parse_cohort_setting(setting, allow_index_day=allow_index_day)
        if cohort_parsed is not None:
            if cohort_parsed[0] == "drop":
                dropped.append(cohort_parsed[1])
                continue
            _, aid, analysis, spec, exact_cov_ids = cohort_parsed
            entry = MappedAnalysisEntry(aid, spec, analysis)
            by_analysis_id[aid] = entry
            other_entries.append((aid, entry))
            for fe_cid, cid_val in exact_cov_ids:
                by_covariate_id[fe_cid] = (entry, cid_val)
            continue

        days = dict(DEFAULT_DAYS)
        for day_key in DEFAULT_DAYS:
            val = _as_int_or_none(setting.get(day_key))
            if val is not None:
                days[day_key] = val

        if days["endDays"] > 0:
            dropped.append(
                f"FeatureExtraction settings with endDays={days['endDays']} > 0 "
                "(post-index covariates are not allowed in prognos)"
            )
            continue

        exc = _as_int_list(setting.get("excludedCovariateConceptIds"))
        if exc:
            excluded_concepts.extend(exc)
            if bool(setting.get("addDescendantsToExclude")):
                exclude_descendants = True
        inc_concepts = _as_int_list(setting.get("includedCovariateConceptIds"))
        if inc_concepts:
            dropped.append(
                f"includedCovariateConceptIds ({len(inc_concepts)} concepts) has no "
                "include-list filter on prognos Covariates"
            )
        inc_ids = _as_int_list(setting.get("includedCovariateIds"))
        if inc_ids:
            dropped.append(
                f"includedCovariateIds ({len(inc_ids)} ids) has no include-list filter "
                "on prognos Covariates"
            )

        for key, value in setting.items():
            if key in _METADATA_KEYS or value is not True:
                continue
            if key in FE_SPECS_BY_NAME:
                spec = FE_SPECS_BY_NAME[key]
                if spec.kind.startswith("demo_"):
                    demo_ids.add(spec.analysis_id)
                else:
                    window = _window_for_slot(spec.window_slot, days)
                    analysis = _make_analysis(spec, window, allow_index_day=allow_index_day)
                    entry = MappedAnalysisEntry(spec.analysis_id, spec, analysis)
                    by_analysis_id[spec.analysis_id] = entry
                    other_entries.append((spec.analysis_id, entry))
            elif key in _UNMAPPED_FE_NAMES:
                dropped.append(f"FeatureExtraction analysis {key} has no prognos equivalent")
            else:
                dropped.append(f"Unrecognised FeatureExtraction setting {key!r}")

    demo_analyses, demo_by_id = _assemble_demographics(demo_ids)
    for aid, demo_analysis in demo_by_id.items():
        by_analysis_id[aid] = MappedAnalysisEntry(aid, FE_SPECS_BY_ID[aid], demo_analysis)

    # Canonical order: Demographics first, then other analyses sorted by FE analysis_id.
    other_entries.sort(key=lambda pair: pair[0])
    all_analyses: list[CovariateAnalysis] = [
        *demo_analyses,
        *(entry.analysis for _, entry in other_entries),
    ]
    deduped = _dedupe_analyses(all_analyses)
    _repoint_cohorts(deduped, by_analysis_id, by_covariate_id)

    covariates = Covariates(
        deduped,
        exclude_concepts=tuple(sorted(set(excluded_concepts))),
        exclude_descendants=exclude_descendants if excluded_concepts else True,
    )
    return FeCovariateMapping(
        covariates=covariates,
        by_analysis_id=by_analysis_id,
        dropped=tuple(dropped),
        transferred=(
            f"Mapped {len(by_analysis_id)} FeatureExtraction analyses into "
            f"{len(deduped)} prognos covariate analyses",
        )
        if by_analysis_id
        else (),
        by_covariate_id=by_covariate_id,
    )


def map_fe_analysis_ref(
    rows: Sequence[Mapping[str, object]],
    *,
    allow_index_day: bool = False,
    covariate_ref_rows: Sequence[Mapping[str, object]] | None = None,
) -> FeCovariateMapping:
    """Translate an FE ``analysis_ref`` table (list of row dicts) to prognos ``Covariates``."""
    demo_ids: set[int] = set()
    by_analysis_id: dict[int, MappedAnalysisEntry] = {}
    by_covariate_id: dict[int, tuple[MappedAnalysisEntry, int]] = {}
    other_entries: list[tuple[int, MappedAnalysisEntry]] = []
    dropped: list[str] = []

    cov_refs_by_aid: dict[int, list[Mapping[str, object]]] = {}
    if covariate_ref_rows is not None:
        for cr in covariate_ref_rows:
            cr_aid = _as_int_or_none(cr.get("analysisId"))
            if cr_aid is not None:
                cov_refs_by_aid.setdefault(cr_aid, []).append(cr)

    for row in rows:
        aid = _as_int_or_none(row.get("analysisId"))
        name = str(row.get("analysisName") or f"analysis_{aid}")
        if aid is None:
            dropped.append(f"analysis_ref row with missing analysisId ({name})")
            continue
        spec = FE_SPECS_BY_ID.get(aid)
        if spec is None:
            domain_l = str(_unwrap_scalar(row.get("domainId")) or "").strip().lower()
            if domain_l not in ("cohort", "cohort covariate"):
                dropped.append(
                    f"FeatureExtraction analysis {aid} ({name}) has no prognos equivalent"
                )
                continue
            is_bin = str(_unwrap_scalar(row.get("isBinary")) or "Y").strip().upper()
            if is_bin != "Y":
                dropped.append(
                    f"FeatureExtraction cohort analysis {aid} ({name}) is non-binary and has "
                    "no prognos equivalent"
                )
                continue
            start_raw = _as_int_or_none(row.get("startDay"))
            start = None if (start_raw is None or start_raw <= -9999) else start_raw
            end = _as_int_or_none(row.get("endDay"))
            if end is None:
                end = 0
            if end > 0:
                dropped.append(
                    f"FeatureExtraction analysis {aid} ({name}) has endDay={end} > 0 "
                    "(post-index covariates are not allowed in prognos)"
                )
                continue
            window = Window(start, end)
            use_allow = allow_index_day and end == 0
            stride = 100_000 if domain_l == "cohort covariate" else 1000
            cohorts: list[Cohort] = []
            seen_cids: set[int] = set()
            exact_pairs: list[tuple[int, int]] = []
            for cr in cov_refs_by_aid.get(aid, ()):
                fe_cid = _as_int_or_none(cr.get("covariateId"))
                if fe_cid is None:
                    continue
                cr_concept = _as_int_or_none(cr.get("conceptId"))
                if stride == 100_000 and fe_cid >= 100_000:
                    cohort_key = (fe_cid - aid) // 100_000
                elif cr_concept is not None and cr_concept > 0:
                    cohort_key = cr_concept
                else:
                    cohort_key = (fe_cid - aid) // 1000
                if cohort_key < 0:
                    continue
                exact_pairs.append((fe_cid, cohort_key))
                if cohort_key not in seen_cids:
                    seen_cids.add(cohort_key)
                    cr_name = _unwrap_scalar(cr.get("covariateName"))
                    cohorts.append(
                        Cohort(
                            cohort_key,
                            name=str(cr_name) if isinstance(cr_name, str) and cr_name else None,
                        )
                    )
            if not cohorts:
                dropped.append(
                    f"FeatureExtraction cohort analysis {aid} ({name}) has no mapped "
                    "covariate_ref entries"
                )
                continue
            cohort_analysis = CohortPresence(
                cohorts=cohorts, window=window, allow_index_day=use_allow
            )
            cohort_spec = FeAnalysisSpec(
                aid, f"CohortCovariate_{aid}", "cohort", cohort_id_stride=stride
            )
            entry = MappedAnalysisEntry(aid, cohort_spec, cohort_analysis)
            by_analysis_id[aid] = entry
            other_entries.append((aid, entry))
            for fe_cid, cohort_key in exact_pairs:
                by_covariate_id[fe_cid] = (entry, cohort_key)
            continue
        if spec.kind.startswith("demo_"):
            demo_ids.add(aid)
            continue
        start = _as_int_or_none(row.get("startDay"))
        end = _as_int_or_none(row.get("endDay"))
        if end is None:
            end = 0
        if end > 0:
            dropped.append(
                f"FeatureExtraction analysis {aid} ({name}) has endDay={end} > 0 "
                "(post-index covariates are not allowed in prognos)"
            )
            continue
        if spec.window_slot == "any":
            start = None
        elif spec.window_slot == "overlap":
            start = end
        window = Window(start, end)
        analysis = _make_analysis(spec, window, allow_index_day=allow_index_day)
        entry = MappedAnalysisEntry(aid, spec, analysis)
        by_analysis_id[aid] = entry
        other_entries.append((aid, entry))

    demo_analyses, demo_by_id = _assemble_demographics(demo_ids)
    for aid, demo_analysis in demo_by_id.items():
        by_analysis_id[aid] = MappedAnalysisEntry(aid, FE_SPECS_BY_ID[aid], demo_analysis)

    other_entries.sort(key=lambda pair: pair[0])
    all_analyses: list[CovariateAnalysis] = [
        *demo_analyses,
        *(entry.analysis for _, entry in other_entries),
    ]
    deduped = _dedupe_analyses(all_analyses)
    _repoint_cohorts(deduped, by_analysis_id, by_covariate_id)
    covariates = Covariates(deduped)
    transferred = (
        (
            f"Mapped {len(by_analysis_id)} FeatureExtraction analyses into "
            f"{len(deduped)} prognos covariate analyses",
        )
        if by_analysis_id
        else ()
    )
    return FeCovariateMapping(
        covariates=covariates,
        by_analysis_id=by_analysis_id,
        dropped=tuple(dropped),
        transferred=transferred,
        by_covariate_id=by_covariate_id,
    )


def map_fe_covariate_id(
    fe_covariate_id: int,
    mapping: FeCovariateMapping,
    *,
    analysis_id: int | None = None,
    concept_id: int | None = None,
    covariate_name: str | None = None,
) -> MappedCovariate | None:
    """Decode one FeatureExtraction ``covariateId`` into a prognos ``MappedCovariate``.

    Returns ``None`` if the analysis is not mapped in ``mapping`` or the encoding is
    invalid for that analysis.
    """
    aid = analysis_id if analysis_id is not None else int(fe_covariate_id % 1000)
    exact = mapping.by_covariate_id.get(fe_covariate_id)
    exact_cohort_key: int | None = None
    if exact is not None:
        entry, exact_cohort_key = exact
        aid = entry.analysis_id
    else:
        entry_opt = mapping.by_analysis_id.get(aid)
        if entry_opt is None:
            return None
        entry = entry_opt
    spec = entry.spec
    analysis = entry.analysis
    identity = analysis_identity(analysis)
    window = analysis.window
    w_start = None if window is None else window.start
    w_end = None if window is None else window.end

    unit_concept_id: int | None = None
    value_concept_id: int | None = None
    key: int
    default_name: str

    if spec.kind == "demo_gender":
        key = (
            concept_id
            if (concept_id is not None and concept_id > 0)
            else (fe_covariate_id - aid) // 1000
        )
        if key not in (8507, 8532):
            return None
        default_name = "sex = female" if key == 8532 else "sex = male"
    elif spec.kind == "demo_age":
        key = AGE_YEARS_KEY
        default_name = "age in years"
    elif spec.kind == "demo_age_group":
        group = (fe_covariate_id - aid) // 1000
        if group < 0:
            return None
        key = -(100 + group)
        default_name = f"age group: {group * 5}-{group * 5 + 4}"
    elif spec.kind == "demo_race":
        key = (
            concept_id
            if (concept_id is not None and concept_id > 0)
            else (fe_covariate_id - aid) // 1000
        )
        if key <= 0:
            return None
        value_concept_id = ATTRIBUTE_CODES["race"]
        default_name = f"race = concept {key}"
    elif spec.kind == "demo_ethnicity":
        key = (
            concept_id
            if (concept_id is not None and concept_id > 0)
            else (fe_covariate_id - aid) // 1000
        )
        if key <= 0:
            return None
        value_concept_id = ATTRIBUTE_CODES["ethnicity"]
        default_name = f"ethnicity = concept {key}"
    elif spec.kind == "demo_year":
        year = (fe_covariate_id - aid) // 1000
        if year <= 0:
            return None
        key = -year
        default_name = f"index year: {year}"
    elif spec.kind == "demo_month":
        month = (fe_covariate_id - aid) // 1000
        if not 1 <= month <= 12:
            return None
        key = -(200 + month)
        default_name = f"index month: {month}"
    elif spec.kind == "concepts":
        key = (
            concept_id
            if (concept_id is not None and concept_id > 0)
            else (fe_covariate_id - aid) // 1000
        )
        default_name = f"{analysis_label(analysis)}: concept {key}"
    elif spec.kind == "meas_value":
        rem = (fe_covariate_id - aid) // 1000
        unit_concept_id = rem % 1000
        key = concept_id if (concept_id is not None and concept_id > 0) else rem // 1000
        default_name = f"{analysis_label(analysis)}: concept {key} (unit {unit_concept_id})"
    elif spec.kind == "meas_range":
        rem = (fe_covariate_id - aid) // 1000
        rg = rem % 10
        if rg not in _FE_RANGE_TO_PROGNOS:
            return None
        key = concept_id if (concept_id is not None and concept_id > 0) else rem // 10
        unit_concept_id = 0
        value_concept_id = _FE_RANGE_TO_PROGNOS[rg]
        rg_name = {1: "below", 2: "within", 3: "above"}[rg]
        default_name = f"{analysis_label(analysis)}: concept {key}: {rg_name} normal range"
    elif spec.kind in ("risk_score", "concept_counts"):
        key = 0
        default_name = analysis_label(analysis)
    elif spec.kind == "cohort":
        if exact_cohort_key is not None:
            key = exact_cohort_key
        elif spec.cohort_id_stride == 100_000 and fe_covariate_id >= 100_000:
            key = (fe_covariate_id - aid) // 100_000
        elif concept_id is not None and concept_id > 0:
            key = concept_id
        else:
            key = (fe_covariate_id - aid) // 1000
        if key < 0:
            return None
        default_name = f"{analysis_label(analysis)}: Cohort {key}"
    else:
        return None

    structured = (identity, int(key), unit_concept_id, value_concept_id, w_start, w_end)
    pg_cid = covariate_id(structured)
    is_binary, missing_means_zero = _covariate_kind(analysis, int(key))
    name = covariate_name if covariate_name else default_name
    return MappedCovariate(
        covariate_id=pg_cid,
        name=name,
        analysis=identity,
        concept_id=int(key),
        unit_concept_id=unit_concept_id,
        value_concept_id=value_concept_id,
        window_start=w_start,
        window_end=w_end,
        is_binary=is_binary,
        missing_means_zero=missing_means_zero,
    )


# --- prognos -> FeatureExtraction (for export_model) --------------------------------------


@dataclass(frozen=True, slots=True)
class ExportedFeSpec:
    """FeatureExtraction settings JSON and reverse lookup for ``export_model``."""

    settings: dict[str, object]
    analysis_to_fe_ids: dict[str, dict[tuple[int | None, int | None], int]]
    notes: tuple[str, ...]


def _assign_window_slots(
    starts: set[int],
) -> dict[int, Literal["long", "medium", "short"]]:
    """Assign up to three distinct finite start days to FE's long/medium/short slots."""
    if len(starts) > 3:
        raise DataError(
            message(
                "The model uses more than three finite lookback windows.",
                "R FeatureExtraction supports at most three finite windows "
                "(longTermStartDays, mediumTermStartDays, shortTermStartDays).",
                "Use at most three finite lookback windows to export to R.",
                sorted(starts),
            )
        )
    ordered = sorted(starts)  # most negative first (longest lookback -> long)
    assignment: dict[int, Literal["long", "medium", "short"]] = {}
    remaining_slots: list[Literal["long", "medium", "short"]] = ["long", "medium", "short"]
    # Prefer standard FE defaults when present
    for std_day, std_slot in ((-365, "long"), (-180, "medium"), (-30, "short")):
        if std_day in ordered and std_slot in remaining_slots:
            assignment[std_day] = std_slot
            remaining_slots.remove(std_slot)
    for day in ordered:
        if day not in assignment:
            assignment[day] = remaining_slots.pop(0)
    return assignment


def _find_fe_spec_for_concepts(
    domain: Domain,
    eras: bool,
    ancestors: bool,
    slot: _WindowSlot,
) -> tuple[FeAnalysisSpec, str | None]:
    note: str | None = None
    target_eras = eras
    if ancestors and not eras and domain in ("condition", "drug"):
        # FeatureExtraction defines ancestor groups only on *_era tables.
        target_eras = True
        note = (
            f"Concepts(domain={domain!r}, eras=False, ancestors=True) exported as "
            f"FeatureExtraction {domain}_era group analysis (FE only builds groups on era tables)"
        )
    for spec in FE_SPECS_BY_ID.values():
        if (
            spec.kind == "concepts"
            and spec.domain == domain
            and spec.eras == target_eras
            and spec.ancestors == ancestors
            and spec.window_slot == slot
        ):
            return spec, note
    raise DataError(
        message(
            f"R FeatureExtraction has no matching analysis for Concepts(domain={domain!r}, "
            f"eras={eras}, ancestors={ancestors}, slot={slot!r}).",
            "Only standard OMOP domains and FeatureExtraction window slots can be exported.",
            "Adjust the covariate specification to match FeatureExtraction analyses.",
            (domain, eras, ancestors, slot),
        )
    )


def prognos_to_fe_settings(covariates: Covariates) -> ExportedFeSpec:
    """Convert a prognos `Covariates` into R FeatureExtraction ``covariateSettings`` JSON.

    Raises:
        DataError: If any analysis cannot be represented in R FeatureExtraction (such as
            ``Events``, ``CohortPresence``, custom analyses, non-``"last"`` measurement
            aggregates, bounded risk-score windows, or incompatible end days).
    """
    if not covariates.analyses:
        raise DataError(
            message(
                "The model has no covariate specification to export.",
                "R FeatureExtraction needs explicit covariate settings to extract predictors.",
                "Use a model developed with built-in prognos covariates.",
                covariates,
            )
        )

    end_days: set[int] = set()
    finite_starts: set[int] = set()
    for analysis in covariates.analyses:
        if not isinstance(
            analysis, (Demographics, Concepts, MeasurementValues, RiskScore, ConceptCounts)
        ):
            raise DataError(
                message(
                    f"R FeatureExtraction cannot produce {type(analysis).__name__} covariates.",
                    "Only Demographics, Concepts, MeasurementValues, RiskScore and "
                    "ConceptCounts can be exported to R FeatureExtraction.",
                    "Refit the model using FeatureExtraction-compatible covariates.",
                    type(analysis).__name__,
                )
            )
        if isinstance(analysis, Concepts) and analysis.value != "presence":
            raise DataError(
                message(
                    f"Concepts(value={analysis.value!r}) is not supported by R FeatureExtraction.",
                    "R FeatureExtraction extracts binary presence indicators for concept analyses.",
                    "Use value='presence' to export to R.",
                    analysis,
                )
            )
        if isinstance(analysis, MeasurementValues) and (
            analysis.aggregate != "last" or analysis.domain != "measurement"
        ):
            raise DataError(
                message(
                    f"MeasurementValues(domain={analysis.domain!r}, "
                    f"aggregate={analysis.aggregate!r}) is not supported by R FeatureExtraction.",
                    "R FeatureExtraction only exports the last value from the measurement table.",
                    "Use domain='measurement' and aggregate='last' to export to R.",
                    analysis,
                )
            )
        if isinstance(analysis, RiskScore) and analysis.window.start is not None:
            raise DataError(
                message(
                    f"RiskScore(score={analysis.score!r}) has a bounded start day "
                    f"({analysis.window.start}).",
                    "R FeatureExtraction always computes risk scores over all prior history.",
                    "Use Window(None, end_day) for RiskScore to export to R.",
                    analysis,
                )
            )
        if isinstance(analysis, ConceptCounts):
            if analysis.domain == "device":
                raise DataError(
                    message(
                        "ConceptCounts(domain='device') has no R FeatureExtraction equivalent.",
                        "FeatureExtraction counts conditions, drugs, procedures, measurements, "
                        "observations and visits.",
                        "Remove device counts to export to R.",
                        analysis,
                    )
                )
            if analysis.window.start is None:
                raise DataError(
                    message(
                        "ConceptCounts with open start (Window(None, ...)) has no "
                        "R FeatureExtraction equivalent.",
                        "FeatureExtraction concept counts require a bounded lookback window.",
                        "Use a bounded window such as Window(-365, -1).",
                        analysis,
                    )
                )
        if analysis.window is not None:
            end_days.add(analysis.window.end)
            if analysis.window.start is not None and analysis.window.start != analysis.window.end:
                finite_starts.add(analysis.window.start)

    if len(end_days) > 1:
        raise DataError(
            message(
                f"Covariate analyses use different window end days ({sorted(end_days)}).",
                "A single R FeatureExtraction settings object shares one endDays value.",
                "Give every windowed analysis the same window end day.",
                sorted(end_days),
            )
        )
    shared_end = next(iter(end_days)) if end_days else -1
    slot_for_start = _assign_window_slots(finite_starts)

    settings: dict[str, object] = {
        "temporal": False,
        "temporalSequence": False,
    }
    analysis_to_fe_ids: dict[str, dict[tuple[int | None, int | None], int]] = {}
    used_fe_slots: dict[tuple[int, tuple[int | None, int | None]], str] = {}
    notes: list[str] = []

    for analysis in covariates.analyses:
        identity = analysis_identity(analysis)
        if isinstance(analysis, Demographics):
            if analysis.sex:
                settings["DemographicsGender"] = True
            if analysis.age == "years":
                settings["DemographicsAge"] = True
            elif analysis.age == "five_year_groups":
                settings["DemographicsAgeGroup"] = True
            if analysis.race:
                settings["DemographicsRace"] = True
            if analysis.ethnicity:
                settings["DemographicsEthnicity"] = True
            if analysis.index_year:
                settings["DemographicsIndexYear"] = True
            if analysis.index_month:
                settings["DemographicsIndexMonth"] = True
            continue

        assert analysis.window is not None
        w_key = (analysis.window.start, analysis.window.end)
        if analysis.window.start is None:
            slot: _WindowSlot = "any"
        elif analysis.window.start == analysis.window.end:
            slot = "overlap"
        else:
            slot = slot_for_start[analysis.window.start]

        if isinstance(analysis, Concepts):
            spec, note = _find_fe_spec_for_concepts(
                analysis.domain, analysis.eras, analysis.ancestors, slot
            )
            if note is not None and note not in notes:
                notes.append(note)
        elif isinstance(analysis, MeasurementValues):
            target_kind = "meas_range" if analysis.as_range_groups else "meas_value"
            matched = [
                s
                for s in FE_SPECS_BY_ID.values()
                if s.kind == target_kind and s.window_slot == slot
            ]
            if not matched:
                raise DataError(
                    message(
                        f"R FeatureExtraction cannot represent {analysis}.",
                        "MeasurementValues needs an any/long/medium/short window.",
                        "Use a standard lookback window.",
                        analysis,
                    )
                )
            spec = matched[0]
        elif isinstance(analysis, RiskScore):
            matched = [
                s
                for s in FE_SPECS_BY_ID.values()
                if s.kind == "risk_score" and s.score == analysis.score
            ]
            spec = matched[0]
        elif isinstance(analysis, ConceptCounts):
            matched = [
                s
                for s in FE_SPECS_BY_ID.values()
                if s.kind == "concept_counts"
                and s.domain == analysis.domain
                and s.window_slot == slot
            ]
            if not matched:
                raise DataError(
                    message(
                        f"R FeatureExtraction cannot represent {analysis}.",
                        "ConceptCounts requires a long/medium/short lookback window.",
                        "Use a bounded lookback window.",
                        analysis,
                    )
                )
            spec = matched[0]
        else:  # pragma: no cover - guarded above
            raise DataError(
                message(
                    f"Unsupported covariate analysis {type(analysis).__name__}.",
                    "Cannot export to FeatureExtraction.",
                    "Use built-in FeatureExtraction-compatible analyses.",
                    analysis,
                )
            )

        slot_key = (spec.analysis_id, w_key)
        prev_identity = used_fe_slots.get(slot_key)
        if prev_identity is not None and prev_identity != identity:
            raise DataError(
                message(
                    f"Covariate analyses {prev_identity!r} and {identity!r} both map onto "
                    f"FeatureExtraction analysisId {spec.analysis_id} ({spec.fe_name}) for "
                    f"window {w_key}.",
                    "R FeatureExtraction would assign colliding covariateIds in model.json.",
                    "Remove one of the colliding analyses (for example keep only eras=True "
                    "with ancestors=True) before exporting to R.",
                    {"analysis_id": spec.analysis_id, "fe_name": spec.fe_name, "window": w_key},
                )
            )
        used_fe_slots[slot_key] = identity
        settings[spec.fe_name] = True
        analysis_to_fe_ids.setdefault(identity, {})[w_key] = spec.analysis_id

    # Populate day bounds and concept exclusions
    slot_days = {"long": -365, "medium": -180, "short": -30}
    for start_day, assigned in slot_for_start.items():
        slot_days[assigned] = start_day
    settings["includedCovariateConceptIds"] = []
    settings["includedCovariateIds"] = []
    settings["addDescendantsToInclude"] = False
    settings["excludedCovariateConceptIds"] = [int(c) for c in covariates.exclude_concepts]
    settings["addDescendantsToExclude"] = bool(
        covariates.exclude_descendants and bool(covariates.exclude_concepts)
    )
    settings["shortTermStartDays"] = slot_days["short"]
    settings["mediumTermStartDays"] = slot_days["medium"]
    settings["longTermStartDays"] = slot_days["long"]
    settings["endDays"] = shared_end
    settings["attr_class"] = "covariateSettings"
    settings["attr_fun"] = "getDbDefaultCovariateData"

    return ExportedFeSpec(
        settings=settings,
        analysis_to_fe_ids=analysis_to_fe_ids,
        notes=tuple(notes),
    )


def prognos_covariate_to_fe(
    ref_row: Mapping[str, object],
    exported: ExportedFeSpec,
) -> tuple[int, int, int]:
    """Encode one prognos reference row as ``(fe_covariate_id, fe_analysis_id, concept_id)``.

    Raises:
        DataError: If the reference row cannot be encoded for FeatureExtraction.
    """
    identity = str(ref_row["analysis"])
    key = int(cast("int", ref_row["concept_id"]))
    unit = _as_int_or_none(ref_row.get("unit_concept_id"))
    val_concept = _as_int_or_none(ref_row.get("value_concept_id"))
    w_start = _as_int_or_none(ref_row.get("window_start"))
    w_end = _as_int_or_none(ref_row.get("window_end"))

    if identity == "Demographics":
        if key == AGE_YEARS_KEY:
            return 1002, 2, 0
        if -199 <= key <= -100:
            group = -key - 100
            return group * 1000 + 3, 3, 0
        if key in (8507, 8532) and val_concept is None:
            return key * 1000 + 1, 1, key
        if val_concept == ATTRIBUTE_CODES["race"]:
            return key * 1000 + 4, 4, key
        if val_concept == ATTRIBUTE_CODES["ethnicity"]:
            return key * 1000 + 5, 5, key
        if -212 <= key <= -201:
            month = -key - 200
            return month * 1000 + 7, 7, 0
        if key <= -1000:
            year = -key
            return year * 1000 + 6, 6, 0
        raise DataError(
            message(
                f"Cannot encode Demographics covariate key {key} for FeatureExtraction.",
                "Unrecognised demographic covariate key.",
                "Use standard Demographics covariates.",
                ref_row,
            )
        )

    aid = exported.analysis_to_fe_ids.get(identity, {}).get((w_start, w_end))
    if aid is None:
        raise DataError(
            message(
                f"Cannot map covariate from analysis {identity!r} with window {(w_start, w_end)} "
                "to a FeatureExtraction analysisId.",
                "Every covariate in the model must belong to an exported FeatureExtraction "
                "analysis.",
                "Refit or rebuild the model using FeatureExtraction-compatible covariates.",
                ref_row,
            )
        )
    spec = FE_SPECS_BY_ID[aid]
    if spec.kind == "concepts":
        return key * 1000 + aid, aid, key
    if spec.kind in ("risk_score", "concept_counts"):
        return 1000 + aid, aid, 0
    if spec.kind == "meas_value":
        u = 0 if unit is None else unit
        return key * 1_000_000 + (u % 1000) * 1000 + aid, aid, key
    if spec.kind == "meas_range":
        if val_concept not in _PROGNOS_RANGE_TO_FE:
            raise DataError(
                message(
                    f"Unknown measurement range group value_concept_id {val_concept}.",
                    "Expected below (-1), within (-2) or above (-3).",
                    "Export a model built with standard MeasurementValues(as_range_groups=True).",
                    ref_row,
                )
            )
        rg = _PROGNOS_RANGE_TO_FE[val_concept]
        return key * 10_000 + rg * 1000 + aid, aid, key
    raise DataError(
        message(
            f"Unsupported FeatureExtraction encoding for {spec.fe_name}.",
            "Cannot encode this covariate for R.",
            "Use standard FeatureExtraction-compatible covariates.",
            ref_row,
        )
    )
