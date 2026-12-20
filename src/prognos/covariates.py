"""Covariate definitions: what to extract about each person before the index date.

A `Covariates` value is a list of analyses. Each analysis says which records to
look at and in which window. Windows are whole days relative to the index date, both
ends included, and by default they end on day -1, the day before the index date.
"""

from __future__ import annotations

import dataclasses
import html
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar, Literal, cast

from prognos._errors import SpecError, message
from prognos._errors import check_bool as _check_bool
from prognos._errors import check_choice as _check_choice
from prognos._errors import check_int as _check_int
from prognos._errors import check_optional_text as _check_optional_text
from prognos._errors import check_sequence as _as_tuple
from prognos._errors import fail_field as _fail
from prognos._problem import Cohort

if TYPE_CHECKING:
    from prognos.extend import ExtractionContext

__all__ = [
    "AgeEncoding",
    "CohortPresence",
    "ConceptCounts",
    "ConceptValue",
    "Concepts",
    "CovariateAnalysis",
    "Covariates",
    "Demographics",
    "Domain",
    "Events",
    "MeasurementAggregate",
    "MeasurementDomain",
    "MeasurementValues",
    "RiskScore",
    "Window",
]

Domain = Literal["condition", "drug", "procedure", "measurement", "observation", "device", "visit"]
"""An OMOP clinical domain."""

AgeEncoding = Literal["five_year_groups", "years", "none"]
ConceptValue = Literal["presence", "count", "recency"]
MeasurementAggregate = Literal[
    "last",
    "first",
    "min",
    "max",
    "mean",
    "count",
    "sum",
    "std",
    "delta",
    "trend",
    "range",
    "slope",
]
MeasurementDomain = Literal["measurement", "observation"]

_DOMAINS = ("condition", "drug", "procedure", "measurement", "observation", "device", "visit")
_AGE_ENCODINGS = ("five_year_groups", "years", "none")
_CONCEPT_VALUES = ("presence", "count", "recency")
_MEASUREMENT_AGGREGATES = (
    "last",
    "first",
    "min",
    "max",
    "mean",
    "count",
    "sum",
    "std",
    "delta",
    "trend",
    "range",
    "slope",
)
_RANGE_GROUP_AGGREGATES = ("last", "first", "min", "max", "mean")
_MEASUREMENT_DOMAINS = ("measurement", "observation")


@dataclass(frozen=True, slots=True)
class Window:
    """A period before (or around) the index date, in whole days, both ends included.

    Args:
        start: First day of the window. ``None`` means all history.
        end: Last day of the window. Day 0 is the index date; the default is the day
            before it.

    A window may not end after day 0: covariates never use what happens after the index
    date. It must also end before the time-at-risk starts; that is checked when an
    ``Analysis`` is built and again at the start of ``extract``, before any query.

    Raises:
        SpecError: If ``end`` is before ``start``, or ``end`` is after day 0.

    Example:
        >>> from prognos.covariates import Window
        >>> Window(-365, -1)
        Window(start=-365, end=-1)
    """

    start: int | None = -365
    end: int = -1

    def __post_init__(self) -> None:
        if self.start is not None:
            _check_int("Window", "start", self.start)
        _check_int("Window", "end", self.end)
        if self.end > 0:
            raise SpecError(
                message(
                    f"The covariate window ends on day {self.end}, after the index date.",
                    "Covariates may not use what happens after the index date.",
                    "End the window on day -1, or on day 0 to include the index date.",
                    self,
                )
            )
        if self.start is not None and self.end < self.start:
            raise SpecError(
                message(
                    f"The covariate window ends on day {self.end}, before it starts on day "
                    f"{self.start}.",
                    "A window needs at least one day.",
                    "Swap start and end.",
                    self,
                )
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class CovariateAnalysis:
    """Base class of every covariate analysis.

    Subclass it (see `prognos.extend`) to add a new kind of covariate.

    Two class attributes describe the covariates an analysis produces. They decide how
    the covariates are stored and how the default preprocessing treats them:

    - ``is_binary``: every value is 0 or 1. Binary covariates are not normalised.
    - ``missing_means_zero``: a person with no record has the value 0. When false (for
      example a laboratory value), an absent value is missing; linear and neural models
      impute it in their default preprocessing, while tree models (``XGBoost``,
      ``LightGBM``) handle missing values natively.

    Args:
        name: A label that is unique within one `Covariates`. Defaults to a name
            derived from the analysis and its window.
        window: The period to look in, or ``None`` for an analysis that has no window
            (such as demographics on the index date).
        allow_index_day: Let the window include the index day although the time-at-risk
            starts on it. A window normally may not reach into the time-at-risk: a
            record made on a day when the outcome can already have happened may be
            there because of the outcome. Set this only for facts about the index
            event itself that are known when the prediction is made, such as the type
            of surgery in a cohort of people having surgery. It changes no covariate's
            identity; ``diagnose`` lists the analyses that use it.

    Raises:
        SpecError: If ``allow_index_day`` is set on an analysis whose window does not
            end on day 0, where it would do nothing.
    """

    is_binary: ClassVar[bool] = True
    missing_means_zero: ClassVar[bool] = True
    covariate_key_is_concept: ClassVar[bool] = False
    """Set to ``True`` in a custom analysis whose ``covariate_key`` is a concept id, so
    that ``Covariates.exclude_concepts`` removes its covariates for excluded concepts."""

    name: str | None = None
    window: Window | None = None
    allow_index_day: bool = False

    def __post_init__(self) -> None:
        _check_analysis(self)

    def build_sql(self, context: ExtractionContext) -> str:
        """Return a query that computes this analysis for the entries in the context.

        Custom analyses implement this. The built-in analyses implement the same
        method.

        The query must return the columns ``row_id``, ``covariate_key`` (an integer that
        identifies the covariate within this analysis, such as a concept id),
        ``covariate_name`` and ``value``. Three more columns are optional:
        ``day_offset`` (days from the index date, for dated events), and
        ``unit_concept_id`` and ``value_concept_id``, which become part of the
        covariate's identity next to ``covariate_key``. Cast numeric columns to a
        floating-point type: some drivers return SQL ``NUMERIC`` as text.
        Use `ExtractionContext.in_window` and
        `ExtractionContext.overlaps_window` to write the date conditions.

        Args:
            context: Table names, the dialect and the entries to compute for.

        Returns:
            The SQL text, in the context's dialect.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement build_sql(), so it cannot be extracted. "
            f"Implement {type(self).__name__}.build_sql(context) "
            "(see prognos.extend.CovariateAnalysis)."
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class Demographics(CovariateAnalysis):
    """Age, sex and other facts about the person on the index date.

    Args:
        age: How age is encoded.
        sex: Include sex.
        race: Include race.
        ethnicity: Include ethnicity.
        index_year: Include the calendar year of the index date. Off by default: a model
            that uses it cannot be applied in later years.
        index_month: Include the calendar month of the index date.
        name: A label for the analysis. It never changes a covariate's identity.
        window: Not used: demographics describe the person on the index date.

    Raises:
        SpecError: If an argument has the wrong type or ``window`` is given.

    Example:
        >>> from prognos.covariates import Demographics
        >>> demographics = Demographics(age="years", race=True)
    """

    age: AgeEncoding = "five_year_groups"
    sex: bool = True
    race: bool = False
    ethnicity: bool = False
    index_year: bool = False
    index_month: bool = False

    def __post_init__(self) -> None:
        _check_analysis(self)
        if self.window is not None:
            _fail(
                "Demographics",
                "window",
                "must be None",
                "Demographics describe the person on the index date and have no window.",
                "Leave the window out.",
                self.window,
            )
        _check_choice("Demographics", "age", self.age, _AGE_ENCODINGS)
        for field_name in ("sex", "race", "ethnicity", "index_year", "index_month"):
            _check_bool("Demographics", field_name, getattr(self, field_name))
        if self.age == "none" and not any(
            (self.sex, self.race, self.ethnicity, self.index_year, self.index_month)
        ):
            raise SpecError(
                message(
                    "Demographics selects no demographic covariates.",
                    "With age='none' and sex, race, ethnicity, index_year and index_month "
                    "all False, this analysis would produce zero covariates.",
                    "Enable at least one demographic field, or remove Demographics() from "
                    "Covariates.",
                    self,
                )
            )

    def build_sql(self, context: ExtractionContext) -> str:
        """Return the query for these demographics; see `CovariateAnalysis.build_sql`."""
        from prognos._db.covariates import demographics_sql

        return demographics_sql(self, context)


@dataclass(frozen=True, slots=True)
class Concepts(CovariateAnalysis):
    """One covariate per concept recorded in the window (binary, count, or recency).

    Args:
        domain: Which clinical domain to read.
        window: The period to look in.
        eras: Read the era table (``condition_era``, ``drug_era``) and match eras that
            overlap the window. If false, read the occurrence table and match records
            that start in the window. Only conditions and drugs have eras.
        ancestors: Also create a covariate for each group a recorded concept belongs
            to. For drugs the groups are ATC classes and standard drug concepts (for
            eras: ingredients); for conditions they are broader SNOMED conditions more
            than two levels below "Clinical finding", without vague headings such as
            "Disorder of ...". The rule is R FeatureExtraction's. Only conditions and
            drugs have groups.
        include_concepts: Optional concept ids to restrict extraction to. When empty
            (the default), all concepts in the domain are extracted.
        value: What value to emit for each recorded concept in the window:

            - ``"presence"`` (default): binary ``1`` if present, ``0`` when absent.
            - ``"count"``: number of records in the window (additive across ancestor
              groups when ``ancestors=True``), ``0`` when absent.
            - ``"recency"``: bounded smooth proximity ``1 / (1 + ln(1 + days_since_last))``
              in ``(0, 1]`` from the most recent record in the window (max across
              descendants when ``ancestors=True``), ``0`` when absent.

    Raises:
        SpecError: If the domain is unknown, ``include_concepts`` holds invalid ids, or
            ``eras`` or ``ancestors`` is asked for a domain other than conditions and
            drugs.

    Example:
        >>> from prognos.covariates import Concepts, Window
        >>> drugs = Concepts("drug", window=Window(-30, -1), ancestors=True)
    """

    domain: Domain
    window: Window = field(default=Window(-365, -1), kw_only=True)
    eras: bool = field(default=False, kw_only=True)
    ancestors: bool = field(default=False, kw_only=True)
    include_concepts: Sequence[int] = field(default=(), kw_only=True)
    value: ConceptValue = field(
        default="presence", kw_only=True, metadata={"omit_if_default": True}
    )

    def __post_init__(self) -> None:
        _check_analysis(self, needs_window=True)
        _check_choice("Concepts", "domain", self.domain, _DOMAINS)
        _check_bool("Concepts", "eras", self.eras)
        _check_bool("Concepts", "ancestors", self.ancestors)
        _check_choice("Concepts", "value", self.value, _CONCEPT_VALUES)
        object.__setattr__(
            self,
            "include_concepts",
            _check_include_concepts("Concepts", self.include_concepts),
        )
        if self.ancestors and self.domain not in ("condition", "drug"):
            _fail(
                "Concepts",
                "ancestors",
                f"cannot be True for the {self.domain} domain",
                "Groups are defined for conditions and drugs only.",
                "Set ancestors=False, or use the condition or drug domain.",
                self,
            )
        if self.eras and self.domain not in ("condition", "drug"):
            _fail(
                "Concepts",
                "eras",
                f"cannot be True for the {self.domain} domain",
                "Only conditions and drugs have era tables.",
                "Set eras=False, or use the condition or drug domain.",
                self,
            )

    def build_sql(self, context: ExtractionContext) -> str:
        """Return the query for these concepts; see `CovariateAnalysis.build_sql`."""
        from prognos._db.covariates import concepts_sql

        return concepts_sql(self, context)


@dataclass(frozen=True, slots=True)
class ConceptCounts(CovariateAnalysis):
    """One numeric covariate: how many distinct concepts or visits are in the window.

    A person with no record has the count 0. The counts follow R FeatureExtraction:
    conditions and drugs are counted from the era tables, so drugs are counted as
    ingredients; a record counts if it overlaps the window; visits are counted one by
    one, not by distinct concept.

    Args:
        domain: Which clinical domain to count.
        window: The period to look in.

    Raises:
        SpecError: If the domain is unknown or the window is not a ``Window``.

    Example:
        >>> from prognos.covariates import ConceptCounts
        >>> visits = ConceptCounts("visit")
    """

    is_binary: ClassVar[bool] = False

    domain: Domain
    window: Window = field(default=Window(-365, -1), kw_only=True)

    def __post_init__(self) -> None:
        _check_analysis(self, needs_window=True)
        _check_choice("ConceptCounts", "domain", self.domain, _DOMAINS)

    def build_sql(self, context: ExtractionContext) -> str:
        """Return the query for these counts; see `CovariateAnalysis.build_sql`."""
        from prognos._db.covariates import concept_counts_sql

        return concept_counts_sql(self, context)


@dataclass(frozen=True, slots=True, kw_only=True)
class MeasurementValues(CovariateAnalysis):
    """One numeric covariate per measurement concept and unit.

    A person with no measurement in the window has a missing value, not 0. Linear and
    neural models impute it in their default preprocessing, while tree models
    (``XGBoost``, ``LightGBM``) handle missing values natively (for custom estimators or
    ``SklearnClassifier``, add ``Impute()`` explicitly if the estimator cannot consume
    missing entries). With ``as_range_groups`` the covariates are binary. A
    measurement without a unit has the unit 0. A measured value of exactly 0 is kept as
    a stored 0, which is not the same as missing. Values are stored as 32-bit floats,
    which keep about seven significant digits.

    Args:
        window: The period to look in.
        aggregate: Summary statistic when a person has several values in the window:
            ``"last"`` (latest date, lowest value tie-break), ``"first"`` (earliest date,
            lowest value tie-break), ``"min"``, ``"max"``, ``"mean"``, ``"count"``,
            ``"sum"``, ``"std"`` (sample standard deviation, omitted when count < 2),
            ``"delta"`` (``last - mean``, omitted when count < 2), ``"trend"``
            (``last - first``, omitted when count < 2), ``"range"`` (``max - min``,
            omitted when count < 2), or ``"slope"`` (OLS change per day vs date offset,
            omitted when fewer than two distinct dates are recorded).
        as_range_groups: Instead of the value, create binary covariates for below,
            within and above the normal range recorded with the measurement. The
            aggregate picks the group: the group of the last value, the lowest or the
            highest group seen, or the group of the mean. Measurements without a value
            or a range are skipped; the ends of the range count as within.
        include_concepts: Optional measurement concept ids to restrict extraction to.
            When empty (the default), all measurements are extracted.

    Raises:
        SpecError: If ``aggregate`` is invalid, combined incompatibly with
            ``as_range_groups=True``, or ``include_concepts`` holds invalid ids.

    Example:
        >>> from prognos.covariates import MeasurementValues, Window
        >>> values = MeasurementValues(window=Window(-180, -1), aggregate="mean")
    """

    is_binary: ClassVar[bool] = False
    missing_means_zero: ClassVar[bool] = False

    window: Window = Window(-365, -1)
    aggregate: MeasurementAggregate = "last"
    as_range_groups: bool = False
    include_concepts: Sequence[int] = ()
    domain: MeasurementDomain = field(default="measurement", metadata={"omit_if_default": True})

    def __post_init__(self) -> None:
        _check_analysis(self, needs_window=True)
        _check_choice("MeasurementValues", "aggregate", self.aggregate, _MEASUREMENT_AGGREGATES)
        _check_bool("MeasurementValues", "as_range_groups", self.as_range_groups)
        _check_choice("MeasurementValues", "domain", self.domain, _MEASUREMENT_DOMAINS)
        if self.as_range_groups and self.domain != "measurement":
            _fail(
                "MeasurementValues",
                "as_range_groups",
                f"cannot be True for domain={self.domain!r}",
                "Only the OMOP measurement table stores range_low and range_high.",
                "Set as_range_groups=False, or use domain='measurement'.",
                self,
            )
        if self.as_range_groups and self.aggregate not in _RANGE_GROUP_AGGREGATES:
            _fail(
                "MeasurementValues",
                "aggregate",
                f"{self.aggregate!r} cannot be combined with as_range_groups=True",
                "Range groups classify measured values against normal bounds; counts, sums, "
                "spreads, and trajectories are not comparable to normal ranges.",
                "Set as_range_groups=False, or use one of 'last', 'first', 'min', 'max', 'mean'.",
                self,
            )
        object.__setattr__(
            self,
            "include_concepts",
            _check_include_concepts("MeasurementValues", self.include_concepts),
        )

    def build_sql(self, context: ExtractionContext) -> str:
        """Return the query for these values; see `CovariateAnalysis.build_sql`."""
        from prognos._db.covariates import measurement_values_sql

        return measurement_values_sql(self, context)


@dataclass(frozen=True, slots=True)
class RiskScore(CovariateAnalysis):
    """An established comorbidity score as one numeric covariate.

    Args:
        score: Which score. Each is ported from R FeatureExtraction. A person who
            scores nothing has no row, which means 0. Age and sex, where a score uses
            them, are taken on the index date whatever the window.
        window: The period to look in. The default is all history up to the day before
            the index date.

    Raises:
        SpecError: If the score is unknown.

    Example:
        >>> from prognos.covariates import RiskScore
        >>> score = RiskScore("cha2ds2_vasc")
    """

    is_binary: ClassVar[bool] = False

    score: Literal["charlson", "chads2", "cha2ds2_vasc", "dcsi"]
    window: Window = field(default=Window(None, -1), kw_only=True)

    def __post_init__(self) -> None:
        _check_analysis(self, needs_window=True)
        _check_choice(
            "RiskScore", "score", self.score, ("charlson", "chads2", "cha2ds2_vasc", "dcsi")
        )

    def build_sql(self, context: ExtractionContext) -> str:
        """Return the query for this score; see `CovariateAnalysis.build_sql`."""
        from prognos._db.risk_scores import risk_score_sql

        return risk_score_sql(self, context)


@dataclass(frozen=True, slots=True)
class CohortPresence(CovariateAnalysis):
    """One binary covariate per cohort: was the person in it during the window?

    Use this for hand-defined predictors, such as the items of a published score.

    Args:
        cohorts: The cohorts, each giving one covariate. A cohort entry counts if it
            overlaps the window. A cohort without entries gives no covariate, with a
            warning.
        window: The period to look in. The default is all history up to the day before
            the index date.

    Raises:
        SpecError: If ``cohorts`` is empty, repeats a cohort, or holds something that is
            not a ``Cohort``.

    Example:
        >>> import prognos as pg
        >>> from prognos.covariates import CohortPresence
        >>> history = CohortPresence([pg.Cohort(11, name="heart failure")])
    """

    cohorts: Sequence[Cohort]
    window: Window = field(default=Window(None, -1), kw_only=True)

    def __post_init__(self) -> None:
        _check_analysis(self, needs_window=True)
        cohorts = _as_tuple("CohortPresence", "cohorts", self.cohorts)
        validated: list[Cohort] = []
        for cohort in cohorts:
            if not isinstance(cohort, Cohort):
                _fail(
                    "CohortPresence",
                    "cohorts",
                    "must hold only Cohort values",
                    "Each cohort gives one covariate.",
                    "Wrap each cohort id in pg.Cohort(...).",
                    cohort,
                )
            validated.append(cohort)
        if len(set(validated)) != len(validated):
            _fail(
                "CohortPresence",
                "cohorts",
                "must not repeat a cohort",
                "Two equal cohorts would produce the same covariate.",
                "Remove the duplicates.",
                cohorts,
            )
        seen_ids: set[int] = set()
        seen_defs: set[str] = set()
        for cohort in validated:
            if cohort.id is not None:
                cid = int(cohort.id)
                if cid in seen_ids:
                    _fail(
                        "CohortPresence",
                        "cohorts",
                        f"repeats cohort id {cid}",
                        "Each cohort in CohortPresence must have a distinct cohort id.",
                        "Give each cohort a distinct id or remove the duplicate.",
                        cohorts,
                    )
                seen_ids.add(cid)
            elif cohort.definition is not None:
                try:
                    canonical = json.dumps(json.loads(cohort.definition), sort_keys=True)
                except (json.JSONDecodeError, TypeError):
                    canonical = cohort.definition
                if canonical in seen_defs:
                    _fail(
                        "CohortPresence",
                        "cohorts",
                        "repeats the same cohort definition",
                        "Two cohorts with identical definitions produce identical covariates.",
                        "Remove the duplicate definition cohort.",
                        cohorts,
                    )
                seen_defs.add(canonical)
        object.__setattr__(self, "cohorts", tuple(validated))

    def build_sql(self, context: ExtractionContext) -> str:
        """Return the query for these cohorts; see `CovariateAnalysis.build_sql`."""
        from prognos._db.covariates import cohort_presence_sql

        return cohort_presence_sql(self, context)


@dataclass(frozen=True, slots=True, kw_only=True)
class Events(CovariateAnalysis):
    """Dated events for sequence models: one row per record, with its day offset.

    Unlike the other analyses this keeps time: each event carries the number of days
    between it and the index date. An event carries presence only, not a value such as
    a laboratory result.

    Models that do not use time see the events as ordinary binary covariates, one per
    concept, over the whole window: they lose recency. To give such a model recent and
    older history separately, use `Concepts` with several windows, as
    `Covariates.default` does.

    Args:
        domains: Which clinical domains to read. Two records of one concept on one
            day give one event.
        window: The period to look in.
        include_concepts: Optional concept ids to restrict extraction to. When empty
            (the default), all concepts in ``domains`` are extracted.

    Raises:
        SpecError: If a domain is unknown or repeated, or ``include_concepts`` holds
            invalid ids.

    Example:
        >>> from prognos.covariates import Events, Window
        >>> events = Events(domains=["condition", "drug"], window=Window(-365, -1))
    """

    domains: Sequence[Domain] = (
        "condition",
        "drug",
        "procedure",
        "measurement",
        "observation",
    )
    window: Window = Window(-730, -1)
    include_concepts: Sequence[int] = ()

    def __post_init__(self) -> None:
        _check_analysis(self, needs_window=True)
        domains = _as_tuple("Events", "domains", self.domains)
        for domain in domains:
            _check_choice("Events", "domains", domain, _DOMAINS)
        if len(set(domains)) != len(domains):
            _fail(
                "Events",
                "domains",
                "must not repeat a domain",
                "A repeated domain would produce every event twice.",
                "Remove the duplicates.",
                domains,
            )
        object.__setattr__(self, "domains", domains)
        object.__setattr__(
            self,
            "include_concepts",
            _check_include_concepts("Events", self.include_concepts),
        )

    def build_sql(self, context: ExtractionContext) -> str:
        """Return the query for these events; see `CovariateAnalysis.build_sql`."""
        from prognos._db.events import events_sql

        return events_sql(self, context)


@dataclass(frozen=True, slots=True)
class Covariates:
    """The covariates to extract: a list of analyses plus concept filters.

    Args:
        analyses: The analyses to run. Names must be unique. An empty list describes
            covariates that were supplied from elsewhere and cannot be extracted.
        exclude_concepts: Concept ids never to use as covariates, for example the drug
            that defines the target cohort.
        exclude_descendants: Also exclude every descendant of ``exclude_concepts``.

    Raises:
        SpecError: If two analyses would produce the same covariate.

    Example:
        >>> import prognos as pg
        >>> from prognos.covariates import Concepts, Demographics, Window
        >>> covariates = pg.Covariates(
        ...     [Demographics(), Concepts(domain="condition", window=Window(-180, -1))]
        ... )
    """

    analyses: Sequence[CovariateAnalysis]
    exclude_concepts: Sequence[int] = field(default=(), kw_only=True)
    exclude_descendants: bool = field(default=True, kw_only=True)

    def __post_init__(self) -> None:
        analyses: list[CovariateAnalysis] = []
        for analysis in _as_tuple("Covariates", "analyses", self.analyses, empty=True):
            if not isinstance(analysis, CovariateAnalysis):
                _fail(
                    "Covariates",
                    "analyses",
                    "must hold only covariate analyses",
                    "Each entry says which records to read and in which window.",
                    "Use the analyses in prognos.covariates, or subclass CovariateAnalysis.",
                    analysis,
                )
            analyses.append(analysis)
        names = [analysis.name for analysis in analyses if analysis.name is not None]
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            raise SpecError(
                message(
                    f"Two analyses have the same name: {', '.join(repeated)}.",
                    "Names identify the covariates an analysis produces.",
                    "Give each analysis a unique name.",
                    repeated,
                )
            )
        contents = [_content(analysis) for analysis in analyses]
        for i, first in enumerate(contents):
            if first in contents[i + 1 :]:
                raise SpecError(
                    message(
                        "Two analyses are the same apart from their name.",
                        "They would produce the same covariates twice.",
                        "Remove one of them.",
                        analyses[i],
                    )
                )
        _check_overlap(analyses)
        exclude = _as_tuple("Covariates", "exclude_concepts", self.exclude_concepts, empty=True)
        for concept_id in exclude:
            _check_int("Covariates", "exclude_concepts", concept_id, minimum=0)
        _check_bool("Covariates", "exclude_descendants", self.exclude_descendants)
        object.__setattr__(self, "analyses", tuple(analyses))
        object.__setattr__(self, "exclude_concepts", exclude)

    @classmethod
    def default(
        cls,
        *,
        end_day: int = -1,
        allow_index_day: bool = False,
        exclude_concepts: Sequence[int] = (),
        exclude_descendants: bool = True,
    ) -> Covariates:
        """Return the default OMOP covariate set.

        Continuous age and sex, per-concept event counts across 1d, 7d, 30d, 60d, 365d,
        and all-time lookbacks with condition/drug ancestor rollups, smooth all-time
        per-concept recency, and numeric measurement/observation value summaries.

        Use `Covariates.plp` for the classic fast binary OHDSI FeatureExtraction set
        (and R PatientLevelPrediction export compatibility), or `Covariates.meds_tab`
        for exact MEDS-Tab paper parity.

        Args:
            end_day: Last day of every window, at most ``0``. Defaults to ``-1`` for
                strict zero-lookahead features. Pass ``0`` to include the index date.
            allow_index_day: Allow every windowed analysis in the set to include day 0
                even when the time-at-risk starts on day 0. Requires ``end_day=0``.
            exclude_concepts: Concept ids never to use as covariates, for example the
                drug that defines the target cohort.
            exclude_descendants: Also exclude every descendant of ``exclude_concepts``.

        Returns:
            The default rich OMOP covariates.

        Raises:
            SpecError: If ``end_day`` is after day 0, or ``allow_index_day=True`` is
                passed without ``end_day=0``.
        """
        _check_int("Covariates.default", "end_day", end_day)
        _check_bool("Covariates.default", "allow_index_day", allow_index_day)
        if end_day > 0:
            raise SpecError(
                message(
                    f"Covariates.default got end_day {end_day}, after the index date.",
                    "Covariates may not use what happens after the index date.",
                    "Pass -1, or 0 to include the index date.",
                    end_day,
                )
            )
        if allow_index_day and end_day != 0:
            raise SpecError(
                message(
                    "Covariates.default got allow_index_day=True, but end_day is not 0.",
                    "allow_index_day only applies to windows ending on day 0.",
                    "Pass end_day=0 alongside allow_index_day=True, or leave allow_index_day "
                    "False.",
                    end_day,
                )
            )
        windows = tuple(w for w in (-1, -7, -30, -60, -365, None) if w is None or w <= end_day)
        return cls.meds_tab(
            end_day=end_day,
            windows=windows,
            ancestors=True,
            recency=True,
            allow_index_day=allow_index_day,
            exclude_concepts=exclude_concepts,
            exclude_descendants=exclude_descendants,
        )

    @classmethod
    def plp(
        cls,
        *,
        end_day: int = -1,
        allow_index_day: bool = False,
        exclude_concepts: Sequence[int] = (),
        exclude_descendants: bool = True,
    ) -> Covariates:
        """Return the classic OHDSI FeatureExtraction / PatientLevelPrediction covariate set.

        Sex, five-year age groups, and binary conditions, drugs, procedures, measurements,
        and observations in the last 365 and 30 days, with drug classes and broader
        conditions, plus the Charlson index. Pair with ``prognos.preprocessing.plp()``
        for direct Parquet-to-Cyclops streaming and R PatientLevelPrediction export.

        Args:
            end_day: Last day of every window, at most ``0``. Pass ``0`` to include the
                index date, which is what R FeatureExtraction does by default.
            allow_index_day: Allow every windowed analysis in the set to include day 0
                even when the time-at-risk starts on day 0. Requires ``end_day=0``.
            exclude_concepts: Concept ids never to use as covariates, for example the
                drug that defines the target cohort.
            exclude_descendants: Also exclude every descendant of ``exclude_concepts``.

        Returns:
            The classic OHDSI PLP covariates.

        Raises:
            SpecError: If ``end_day`` is after day 0 or before day -30, or
                ``allow_index_day=True`` is passed without ``end_day=0``.
        """
        _check_int("Covariates.plp", "end_day", end_day)
        _check_bool("Covariates.plp", "allow_index_day", allow_index_day)
        if end_day > 0:
            raise SpecError(
                message(
                    f"Covariates.plp got end_day {end_day}, after the index date.",
                    "Covariates may not use what happens after the index date.",
                    "Pass -1, or 0 to include the index date.",
                    end_day,
                )
            )
        if end_day < -30:
            raise SpecError(
                message(
                    f"Covariates.plp got end_day {end_day}, before day -30.",
                    "The PLP set has windows that start on day -30, so they must "
                    "end on or after that day.",
                    "Pass an end_day from -30 to 0, or build the analyses yourself with "
                    "the windows you need.",
                    end_day,
                )
            )
        if allow_index_day and end_day != 0:
            raise SpecError(
                message(
                    "Covariates.plp got allow_index_day=True, but end_day is not 0.",
                    "allow_index_day only applies to windows ending on day 0.",
                    "Pass end_day=0 alongside allow_index_day=True, or leave allow_index_day "
                    "False.",
                    end_day,
                )
            )
        domains: tuple[Domain, ...] = (
            "condition",
            "drug",
            "procedure",
            "measurement",
            "observation",
        )
        analyses: list[CovariateAnalysis] = [Demographics(age="five_year_groups", sex=True)]
        for start in (-365, -30):
            for domain in domains:
                analyses.append(
                    Concepts(
                        domain=domain,
                        window=Window(start, end_day),
                        ancestors=domain in ("condition", "drug"),
                        allow_index_day=allow_index_day,
                    )
                )
        analyses.append(
            RiskScore(
                score="charlson",
                window=Window(None, end_day),
                allow_index_day=allow_index_day,
            )
        )
        return cls(
            analyses,
            exclude_concepts=exclude_concepts,
            exclude_descendants=exclude_descendants,
        )

    @classmethod
    def meds_tab(
        cls,
        *,
        end_day: int = -1,
        windows: Sequence[int | None] = (-1, -7, -30, -60, -365, None),
        domains: Sequence[Domain] = _DOMAINS,
        measurement_aggregates: Sequence[MeasurementAggregate] = (
            "count",
            "last",
            "min",
            "max",
            "mean",
            "std",
        ),
        include_observation_values: bool = True,
        ancestors: bool = False,
        recency: bool = False,
        allow_index_day: bool = False,
        exclude_concepts: Sequence[int] = (),
        exclude_descendants: bool = True,
    ) -> Covariates:
        """Return a MEDS-Tab-style multi-window count and numeric summary covariate set.

        Extracts continuous age and sex, per-concept event counts across each lookback
        window and clinical domain, and numeric value summaries from ``measurement``
        (and optionally ``observation``) across the same windows.

        Args:
            end_day: Last day of every window, at most ``0``. Defaults to ``-1`` for
                strict zero-lookahead features.
            windows: Start days for the lookback windows (``None`` means all history).
                Defaults to 1d, 7d, 30d, 60d, 365d, and all-time lookbacks.
            domains: OMOP clinical domains to extract per-concept counts for.
            measurement_aggregates: Summary statistics to extract per numeric
                measurement (and observation) concept and unit in each window. Pass
                ``()`` to omit numeric value summaries.
            include_observation_values: Also extract numeric ``observation.value_as_number``
                summaries alongside ``measurement.value_as_number``.
            ancestors: Roll up condition and drug counts to SNOMED/ATC ancestor groups.
            recency: Also include all-time smooth recency covariates
                (``Concepts(..., value="recency")``) for each clinical domain.
            allow_index_day: Allow windows ending on day 0 when time-at-risk starts on
                day 0. Requires ``end_day=0``.
            exclude_concepts: Concept ids never to use as covariates.
            exclude_descendants: Also exclude every descendant of ``exclude_concepts``.

        Returns:
            A `Covariates` specification matching MEDS-Tab multi-window features.

        Raises:
            SpecError: If ``end_day``, ``windows``, ``domains``, or
                ``measurement_aggregates`` are invalid.
        """
        _check_int("Covariates.meds_tab", "end_day", end_day)
        _check_bool("Covariates.meds_tab", "include_observation_values", include_observation_values)
        _check_bool("Covariates.meds_tab", "ancestors", ancestors)
        _check_bool("Covariates.meds_tab", "recency", recency)
        _check_bool("Covariates.meds_tab", "allow_index_day", allow_index_day)
        if end_day > 0:
            raise SpecError(
                message(
                    f"Covariates.meds_tab got end_day {end_day}, after the index date.",
                    "Covariates may not use what happens after the index date.",
                    "Pass -1, or 0 to include the index date.",
                    end_day,
                )
            )
        if allow_index_day and end_day != 0:
            raise SpecError(
                message(
                    "Covariates.meds_tab got allow_index_day=True, but end_day is not 0.",
                    "allow_index_day only applies to windows ending on day 0.",
                    "Pass end_day=0 alongside allow_index_day=True, or leave allow_index_day "
                    "False.",
                    end_day,
                )
            )
        raw_windows = _as_tuple("Covariates.meds_tab", "windows", windows)
        parsed_windows: list[Window] = []
        seen_windows: set[Window] = set()
        for start in raw_windows:
            start_day: int | None
            if start is not None:
                _check_int("Covariates.meds_tab", "windows", start)
                assert isinstance(start, int)
                start_day = int(start)
            else:
                start_day = None
            win = Window(start_day, end_day)
            if win not in seen_windows:
                seen_windows.add(win)
                parsed_windows.append(win)
        raw_domains = _as_tuple("Covariates.meds_tab", "domains", domains, empty=True)
        parsed_domains: list[Domain] = []
        for dom in raw_domains:
            _check_choice("Covariates.meds_tab", "domains", dom, _DOMAINS)
            typed_dom = cast("Domain", dom)
            if typed_dom not in parsed_domains:
                parsed_domains.append(typed_dom)
        raw_aggs = _as_tuple(
            "Covariates.meds_tab", "measurement_aggregates", measurement_aggregates, empty=True
        )
        parsed_aggs: list[MeasurementAggregate] = []
        for agg in raw_aggs:
            _check_choice(
                "Covariates.meds_tab", "measurement_aggregates", agg, _MEASUREMENT_AGGREGATES
            )
            typed_agg = cast("MeasurementAggregate", agg)
            if typed_agg not in parsed_aggs:
                parsed_aggs.append(typed_agg)
        analyses: list[CovariateAnalysis] = [Demographics(age="years", sex=True)]
        for domain in parsed_domains:
            use_ancestors = ancestors and domain in ("condition", "drug")
            for win in parsed_windows:
                analyses.append(
                    Concepts(
                        domain=domain,
                        window=win,
                        ancestors=use_ancestors,
                        value="count",
                        allow_index_day=allow_index_day,
                    )
                )
            if recency:
                analyses.append(
                    Concepts(
                        domain=domain,
                        window=Window(None, end_day),
                        ancestors=use_ancestors,
                        value="recency",
                        allow_index_day=allow_index_day,
                    )
                )
        value_domains: tuple[MeasurementDomain, ...] = (
            ("measurement", "observation") if include_observation_values else ("measurement",)
        )
        for vdom in value_domains:
            for agg in parsed_aggs:
                for win in parsed_windows:
                    analyses.append(
                        MeasurementValues(
                            window=win,
                            aggregate=agg,
                            domain=vdom,
                            allow_index_day=allow_index_day,
                        )
                    )
        return cls(
            analyses,
            exclude_concepts=exclude_concepts,
            exclude_descendants=exclude_descendants,
        )

    def add(self, *analyses: CovariateAnalysis) -> Covariates:
        """Return a new `Covariates` with ``analyses`` appended.

        Preserves ``exclude_concepts`` and ``exclude_descendants``.

        Args:
            *analyses: One or more covariate analyses to add.

        Returns:
            A new `Covariates` containing the existing and new analyses.

        Raises:
            SpecError: If any argument is not a ``CovariateAnalysis``, or if adding it
                creates a duplicate or colliding analysis.
        """
        return Covariates(
            (*self.analyses, *analyses),
            exclude_concepts=self.exclude_concepts,
            exclude_descendants=self.exclude_descendants,
        )

    def without(self, *targets: type[CovariateAnalysis] | str | CovariateAnalysis) -> Covariates:
        """Return a new `Covariates` removing any analysis matching ``targets``.

        Each target may be:

        - a `CovariateAnalysis` subclass (removes all analyses of that class),
        - a string (removes the analysis whose ``name`` equals that string), or
        - a `CovariateAnalysis` instance (removes equal analyses).

        Preserves ``exclude_concepts`` and ``exclude_descendants``.

        Args:
            *targets: Analysis classes, names, or instances to drop.

        Returns:
            A new `Covariates` without the matching analyses.

        Raises:
            SpecError: If a target is not a ``CovariateAnalysis`` subclass, string, or
                instance.
        """
        for target in targets:
            _check_analysis_target("Covariates.without", target)
        kept = [a for a in self.analyses if not any(_matches_analysis(a, t) for t in targets)]
        return Covariates(
            kept,
            exclude_concepts=self.exclude_concepts,
            exclude_descendants=self.exclude_descendants,
        )

    def replace(
        self,
        old: type[CovariateAnalysis] | str | CovariateAnalysis,
        new: CovariateAnalysis,
    ) -> Covariates:
        """Return a new `Covariates` with the analysis matching ``old`` replaced by ``new``.

        ``old`` may be a `CovariateAnalysis` subclass, an analysis name string, or
        an analysis instance, and must match exactly one analysis in ``self.analyses``.
        Preserves order, ``exclude_concepts``, and ``exclude_descendants``.

        Args:
            old: Target matching a single existing analysis.
            new: The replacement analysis.

        Returns:
            A new `Covariates` with ``old`` replaced by ``new``.

        Raises:
            SpecError: If ``old`` matches zero or multiple analyses, ``new`` is not a
                ``CovariateAnalysis``, or the replacement collides with another analysis.
        """
        _check_analysis_target("Covariates.replace", old)
        if not isinstance(new, CovariateAnalysis):
            _fail(
                "Covariates.replace",
                "new",
                "must be a CovariateAnalysis instance",
                "The replacement must be a covariate analysis.",
                "Pass an analysis such as Demographics(age='years').",
                new,
            )
        matches = [i for i, a in enumerate(self.analyses) if _matches_analysis(a, old)]
        if not matches:
            raise SpecError(
                message(
                    f"No analysis in Covariates matched {old!r}.",
                    "replace() requires an existing analysis to replace.",
                    "Pass an analysis class, name, or instance present in this Covariates.",
                    old,
                )
            )
        if len(matches) > 1:
            raise SpecError(
                message(
                    f"Multiple analyses ({len(matches)}) in Covariates matched {old!r}.",
                    "replace() only replaces one analysis so it does not silently drop others.",
                    "Pass a specific analysis instance or name, or use .without(...).add(...).",
                    old,
                )
            )
        updated = list(self.analyses)
        updated[matches[0]] = new
        return Covariates(
            updated,
            exclude_concepts=self.exclude_concepts,
            exclude_descendants=self.exclude_descendants,
        )

    def to_json(self) -> str:
        """Return the covariates as versioned JSON."""
        from prognos._codec import to_json

        return to_json(self, kind="covariates")

    @classmethod
    def from_json(cls, text: str) -> Covariates:
        """Rebuild covariates from `to_json` output."""
        from prognos._codec import from_json

        return from_json(text, cls, kind="covariates")

    def _summary_rows(self) -> list[tuple[str, str, str]]:
        rows: list[tuple[str, str, str]] = []
        for analysis in self.analyses:
            kind = type(analysis).__name__
            if analysis.name:
                kind = f"{kind} ({analysis.name})"
            window_obj = getattr(analysis, "window", None)
            if isinstance(window_obj, Window):
                start = "any" if window_obj.start is None else str(window_obj.start)
                win_str = f"{start} to {window_obj.end}d"
            else:
                win_str = "—"
            if isinstance(analysis, Demographics):
                detail = f"age={analysis.age}, sex={analysis.sex}"
            elif isinstance(analysis, Concepts):
                flags = [analysis.domain]
                if analysis.value != "presence":
                    flags.append(analysis.value)
                if analysis.eras:
                    flags.append("eras")
                if analysis.ancestors:
                    flags.append("ancestors")
                if analysis.include_concepts:
                    flags.append(f"{len(analysis.include_concepts)} concept(s)")
                detail = ", ".join(flags)
            elif isinstance(analysis, ConceptCounts):
                detail = analysis.domain
            elif isinstance(analysis, MeasurementValues):
                parts = []
                if analysis.domain != "measurement":
                    parts.append(analysis.domain)
                parts.append(f"aggregate={analysis.aggregate}")
                if analysis.as_range_groups:
                    parts.append("range groups")
                if analysis.include_concepts:
                    parts.append(f"{len(analysis.include_concepts)} concept(s)")
                detail = ", ".join(parts)
            elif isinstance(analysis, RiskScore):
                detail = analysis.score
            elif isinstance(analysis, CohortPresence):
                detail = f"{len(analysis.cohorts)} cohort(s)"
            elif isinstance(analysis, Events):
                detail = ", ".join(analysis.domains)
                if analysis.include_concepts:
                    detail += f" ({len(analysis.include_concepts)} concept(s))"
            else:
                detail = "custom"
            rows.append((kind, detail, win_str))
        return rows

    def __str__(self) -> str:
        """Return a plain-text summary of the covariate analyses."""
        n = len(self.analyses)
        lines = [f"Covariates: {n} {'analysis' if n == 1 else 'analyses'}"]
        rows = self._summary_rows()
        if rows:
            w0 = max(len(r[0]) for r in rows)
            w1 = max(len(r[1]) for r in rows)
            for kind, detail, win_str in rows:
                lines.append(f"  {kind:<{w0}}  {detail:<{w1}}  {win_str}".rstrip())
        if self.exclude_concepts:
            desc = " (including descendants)" if self.exclude_descendants else ""
            lines.append(f"Excluded concepts: {len(self.exclude_concepts):,}{desc}")
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        n = len(self.analyses)
        out = f"<p><strong>Covariates</strong>: {n} {'analysis' if n == 1 else 'analyses'}</p>"
        rows = self._summary_rows()
        if rows:
            body = "".join(
                f"<tr><td>{html.escape(k)}</td><td>{html.escape(d)}</td>"
                f"<td>{html.escape(w)}</td></tr>"
                for k, d, w in rows
            )
            out += (
                "<table><thead><tr><th>analysis</th><th>details</th><th>window</th>"
                f"</tr></thead><tbody>{body}</tbody></table>"
            )
        if self.exclude_concepts:
            desc = " (including descendants)" if self.exclude_descendants else ""
            out += (
                f"<p><small>Excluded concepts: {len(self.exclude_concepts):,}"
                f"{html.escape(desc)}</small></p>"
            )
        return out


def _cohort_identity(cohort: Cohort) -> tuple[str, int | str]:
    """Return a canonical identity key for ``cohort``, handling definition-only cohorts."""
    if cohort.id is not None:
        return ("id", int(cohort.id))
    if cohort.definition is not None:
        try:
            canonical = json.dumps(json.loads(cohort.definition), sort_keys=True)
        except (json.JSONDecodeError, TypeError):
            canonical = cohort.definition
        return ("def", canonical)
    return ("none", "")


def _concepts_overlap(first: Sequence[int], second: Sequence[int]) -> bool:
    """Return True when two ``include_concepts`` filters (empty = all) can overlap."""
    if not first or not second:
        return True
    return not set(first).isdisjoint(second)


def _check_overlap(analyses: Sequence[CovariateAnalysis]) -> None:
    """Refuse analyses that would give the same covariate although they are not equal.

    The cohorts of ``CohortPresence``, the domains of ``Events``, and the
    ``include_concepts`` filters of ``Concepts`` / ``MeasurementValues`` / ``Events``
    are not part of a covariate's identity, so two such analyses with the same window
    and overlapping targets can collide.
    """
    cohorts_seen: dict[tuple[Window, tuple[str, int | str]], CovariateAnalysis] = {}
    events_seen: dict[Window, list[Events]] = {}
    concepts_seen: dict[tuple[str, bool, bool, str, Window], list[Concepts]] = {}
    measurements_seen: dict[tuple[str, str, bool, Window], list[MeasurementValues]] = {}
    for analysis in analyses:
        if type(analysis) is CohortPresence:
            for cohort in analysis.cohorts:
                key = _cohort_identity(cohort)
                first = cohorts_seen.setdefault((analysis.window, key), analysis)
                if first is not analysis:
                    label = (
                        f"cohort {cohort.id}"
                        if cohort.id is not None
                        else f"cohort definition {cohort.name!r}"
                        if cohort.name
                        else "the same cohort definition"
                    )
                    raise SpecError(
                        message(
                            f"Two CohortPresence analyses use {label} with the same window.",
                            "They would produce the same covariate twice.",
                            "List the cohort in one of them, or give them different windows.",
                            analysis,
                        )
                    )
        elif type(analysis) is Events:
            prior_events = events_seen.setdefault(analysis.window, [])
            for prev in prior_events:
                if _concepts_overlap(prev.include_concepts, analysis.include_concepts):
                    raise SpecError(
                        message(
                            "Two Events analyses have the same window.",
                            "An event is identified by its concept and window, not by its "
                            "domain, so a concept recorded in two domains would be produced "
                            "twice.",
                            "Use one Events analysis that lists all the domains.",
                            analysis,
                        )
                    )
            prior_events.append(analysis)
        elif type(analysis) is Concepts:
            ckey = (
                analysis.domain,
                analysis.eras,
                analysis.ancestors,
                analysis.value,
                analysis.window,
            )
            prior_concepts = concepts_seen.setdefault(ckey, [])
            for prev in prior_concepts:
                if analysis.ancestors or _concepts_overlap(
                    prev.include_concepts, analysis.include_concepts
                ):
                    raise SpecError(
                        message(
                            f"Two Concepts analyses for the {analysis.domain} domain overlap in "
                            "the same window.",
                            "include_concepts filters which records are read without changing "
                            "covariate ids, so overlapping concept sets (or shared ancestors) "
                            "would produce the same covariate twice.",
                            "Combine them into one Concepts analysis, or use disjoint "
                            "include_concepts lists with ancestors=False.",
                            analysis,
                        )
                    )
            prior_concepts.append(analysis)
        elif type(analysis) is MeasurementValues:
            mkey = (analysis.domain, analysis.aggregate, analysis.as_range_groups, analysis.window)
            prior_meas = measurements_seen.setdefault(mkey, [])
            for prev in prior_meas:
                if _concepts_overlap(prev.include_concepts, analysis.include_concepts):
                    raise SpecError(
                        message(
                            "Two MeasurementValues analyses overlap in the same window.",
                            "include_concepts filters which records are read without changing "
                            "covariate ids, so overlapping concept sets would produce the same "
                            "covariate twice.",
                            "Combine them into one MeasurementValues analysis, or use disjoint "
                            "include_concepts lists.",
                            analysis,
                        )
                    )
            prior_meas.append(analysis)


def _check_include_concepts(owner: str, value: Sequence[int]) -> tuple[int, ...]:
    items = _as_tuple(owner, "include_concepts", value, empty=True)
    checked: list[int] = []
    for concept_id in items:
        _check_int(owner, "include_concepts", concept_id, minimum=0)
        assert isinstance(concept_id, int)
        checked.append(int(concept_id))
    return tuple(checked)


def _check_analysis_target(owner: str, target: object) -> None:
    if isinstance(target, CovariateAnalysis) or isinstance(target, str):
        return
    if isinstance(target, type) and issubclass(target, CovariateAnalysis):
        return
    raise SpecError(
        message(
            f"{owner} target must be a CovariateAnalysis subclass, instance, or name string.",
            "Targets select which analyses in Covariates to match.",
            "Pass e.g. RiskScore, 'my_analysis', or an analysis instance.",
            target,
        )
    )


def _matches_analysis(
    analysis: CovariateAnalysis,
    target: type[CovariateAnalysis] | str | CovariateAnalysis,
) -> bool:
    if isinstance(target, type):
        return isinstance(analysis, target)
    if isinstance(target, str):
        return analysis.name == target
    return analysis == target


def _check_analysis(analysis: CovariateAnalysis, *, needs_window: bool = False) -> None:
    """Check the fields every covariate analysis has."""
    owner = type(analysis).__name__
    _check_optional_text(owner, "name", analysis.name)
    if not isinstance(analysis.allow_index_day, bool):
        _fail(
            owner,
            "allow_index_day",
            "must be True or False",
            "It says whether the window may include the index day when the time-at-risk "
            "starts on it.",
            "Pass True or False.",
            analysis.allow_index_day,
        )
    if analysis.allow_index_day and (
        not isinstance(analysis.window, Window) or analysis.window.end != 0
    ):
        _fail(
            owner,
            "allow_index_day",
            "is set, but the window does not end on day 0",
            "It only lets a window that includes the index day be used with a "
            "time-at-risk that starts on the index day; here it would do nothing.",
            "End the window on day 0, or leave allow_index_day out.",
            analysis.window,
        )
    if analysis.window is None and not needs_window:
        return
    if not isinstance(analysis.window, Window):
        _fail(
            owner,
            "window",
            "must be a Window",
            "It is the period to look in, in days relative to the index date.",
            "Pass Window(start, end).",
            analysis.window,
        )


def _content(analysis: CovariateAnalysis) -> tuple[object, ...]:
    """Return what an analysis computes: its class and every field except its name."""
    return (
        type(analysis),
        *(getattr(analysis, f.name) for f in dataclasses.fields(analysis) if f.name != "name"),
    )
