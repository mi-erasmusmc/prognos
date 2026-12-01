"""The prediction problem: target cohort, outcome cohort and time-at-risk."""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
from dataclasses import dataclass, field
from typing import Literal

from prognos._errors import SpecError, expect_path, message
from prognos._errors import check_bool as _check_bool
from prognos._errors import check_choice as _check_choice
from prognos._errors import check_int as _check_int
from prognos._errors import check_optional_date as _check_optional_date
from prognos._errors import check_optional_text as _check_optional_text
from prognos._errors import fail_field as _fail

__all__ = ["Anchor", "Cohort", "FollowUpRule", "PriorOutcomeRule", "Problem", "TimeAtRisk"]

Anchor = Literal["cohort_start", "cohort_end"]
"""The date a time-at-risk bound is counted from: cohort entry or cohort exit."""

FollowUpRule = Literal["keep", "drop", "drop_non_outcomes"]
"""What to do with people who are not observed for the whole time-at-risk.

- ``"keep"``: keep everyone with at least one day at risk. For a binary model, an
  outcome that was not observed counts as no outcome. This is the default. When many
  people leave the database alive before the window ends, it biases the observed risk
  downward, and `prognos.develop` warns when more than 5% of the population has
  incomplete follow-up. For people who died without the outcome the label is correct.
- ``"drop"``: keep only people observed for the whole window.
- ``"drop_non_outcomes"``: keep people observed for the whole window, and people with an
  outcome. This is the default rule of R PatientLevelPrediction; it raises the observed
  risk and is offered for parity only.

Only ``"keep"`` is valid for survival models (for example ``CoxRegression``), because
dropping or conditioning on future follow-up biases survival estimates; survival models
censor each person at the end of their follow-up.
"""

PriorOutcomeRule = Literal["exclude", "keep"]
"""Whether entries with the outcome before the first day at risk are removed."""

_ANCHORS = ("cohort_start", "cohort_end")
_FOLLOW_UP_RULES = ("keep", "drop", "drop_non_outcomes")
_PRIOR_OUTCOME_RULES = ("exclude", "keep")


def _parse_definition(text: str, owner: str) -> dict[str, object]:
    """Parse a cohort definition and return it as a JSON object."""
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as error:
        _fail(
            owner,
            "definition",
            f"is not valid JSON ({error.msg} at line {error.lineno})",
            "A cohort definition is OHDSI Circe JSON.",
            "Export the definition from ATLAS as JSON.",
            text[:80],
        )
    if not isinstance(parsed, dict):
        _fail(
            owner,
            "definition",
            "must be a JSON object",
            "A Circe cohort definition is an object.",
            "Export the definition from ATLAS as JSON.",
            text[:80],
        )
    return parsed


@dataclass(frozen=True, slots=True)
class Cohort:
    """A cohort: a set of people, each with an entry date and an exit date.

    A cohort is either a row set that already exists in the database's cohort table
    (give its ``id``) or a definition to generate (use `from_file`, or pass the
    definition text).

    Args:
        id: The ``cohort_definition_id`` in the cohort table. For a cohort built from a
            definition this may be omitted, and prognos assigns an id in its own table.
        name: A label for reports. Defaults to ``None`` (reports display ``"Cohort <id>"``
            or the definition label; ``Cohort.from_file`` defaults to the file stem).
        definition: The cohort definition as OHDSI Circe JSON text, or ``None`` for a
            cohort that already exists.

    Raises:
        SpecError: If neither ``id`` nor ``definition`` is given.

    Example:
        >>> import prognos as pg
        >>> pg.Cohort(1, name="Celecoxib new users")
        Cohort(id=1, name='Celecoxib new users', definition=None)
    """

    id: int | None = None
    name: str | None = None
    definition: str | None = None

    @classmethod
    def from_file(
        cls, path: str | os.PathLike[str], *, id: int | None = None, name: str | None = None
    ) -> Cohort:
        """Read a cohort definition exported from ATLAS as a Circe JSON file.

        Generating the cohort needs the ``prognos[cohorts]`` extra. Nothing is run here;
        the cohort is generated the first time it is used with a database.

        Args:
            path: The JSON file.
            id: The id to store the cohort under. If omitted, prognos derives one from
                the content of the definition.
            name: A label for reports. Defaults to the file name without its extension.

        Returns:
            A cohort whose ``definition`` is the file's text.

        Raises:
            SpecError: If the file is not valid Circe JSON.

        Example:
            >>> import prognos as pg
            >>> pg.Cohort.from_file("cohorts/gi_bleed.json")  # doctest: +SKIP
        """
        file = expect_path(path, function="Cohort.from_file", argument="path")
        try:
            text = file.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as error:
            raise SpecError(
                message(
                    f"The cohort definition file could not be read: {error}.",
                    "A cohort definition is read from a Circe JSON file.",
                    "Check the path and that the file is UTF-8 text.",
                    str(path),
                )
            ) from error
        parsed = _parse_definition(text, "Cohort.from_file")
        if "PrimaryCriteria" not in parsed:
            _fail(
                "Cohort.from_file",
                "path",
                "does not hold a Circe cohort definition",
                "A Circe definition has a 'PrimaryCriteria' entry.",
                "Export the cohort definition from ATLAS as JSON.",
                str(path),
            )
        if id is None:
            digest = hashlib.sha256(json.dumps(parsed, sort_keys=True).encode("utf-8")).digest()
            raw = int.from_bytes(digest[:4], "big") >> 1
            id = raw if raw != 0 else 1
        return cls(id=id, name=file.stem if name is None else name, definition=text)

    def __repr__(self) -> str:
        if self.definition is None:
            return f"Cohort(id={self.id!r}, name={self.name!r}, definition=None)"
        return (
            f"Cohort(id={self.id!r}, name={self.name!r}, "
            f"definition=<Circe JSON, {len(self.definition):,} chars>)"
        )

    def __post_init__(self) -> None:
        if self.id is None and self.definition is None:
            raise SpecError(
                message(
                    "A cohort needs an id or a definition.",
                    "Without either there is no way to find its people.",
                    "Pass the cohort_definition_id of an existing cohort, or use Cohort.from_file.",
                    self,
                )
            )
        if self.id is not None:
            _check_int("Cohort", "id", self.id, minimum=0)
        _check_optional_text("Cohort", "name", self.name)
        if self.definition is not None:
            if not isinstance(self.definition, str):
                _fail(
                    "Cohort",
                    "definition",
                    "must be JSON text",
                    "A cohort definition is OHDSI Circe JSON text.",
                    "Pass the text of the definition, or use Cohort.from_file.",
                    self.definition,
                )
            parsed = _parse_definition(self.definition, "Cohort")
            object.__setattr__(
                self, "definition", json.dumps(parsed, sort_keys=True, ensure_ascii=False)
            )


@dataclass(frozen=True, slots=True)
class TimeAtRisk:
    """The period, relative to cohort entry, in which the outcome is predicted.

    Both bounds are whole days and both are included. Day 0 is the day of cohort entry.
    The first day at risk is day 1 of the days at risk; a horizon ``h`` means "by the end
    of the ``h``-th day at risk".

    Args:
        start: First day at risk, counted from ``start_anchor``.
        end: Last day at risk, counted from ``end_anchor``.
        start_anchor: The date ``start`` is counted from.
        end_anchor: The date ``end`` is counted from. With ``"cohort_end"`` the window
            length varies between people, so survival horizons must be given explicitly.

    Raises:
        SpecError: If both anchors are equal and ``end`` is before ``start``.

    Example:
        >>> import prognos as pg
        >>> pg.TimeAtRisk(1, 365)
        TimeAtRisk(start=1, end=365, start_anchor='cohort_start', end_anchor='cohort_start')
    """

    start: int
    end: int
    start_anchor: Anchor = field(default="cohort_start", kw_only=True)
    end_anchor: Anchor = field(default="cohort_start", kw_only=True)

    def __post_init__(self) -> None:
        _check_int("TimeAtRisk", "start", self.start)
        _check_int("TimeAtRisk", "end", self.end)
        _check_choice("TimeAtRisk", "start_anchor", self.start_anchor, _ANCHORS)
        _check_choice("TimeAtRisk", "end_anchor", self.end_anchor, _ANCHORS)
        if self.start_anchor == self.end_anchor and self.end < self.start:
            raise SpecError(
                message(
                    f"The time-at-risk ends on day {self.end}, before it starts on day "
                    f"{self.start}.",
                    "A time-at-risk needs at least one day.",
                    "Swap start and end, or anchor the end on the cohort end.",
                    self,
                )
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class Problem:
    """A prediction problem: among the target, who has the outcome in the time-at-risk?

    Only ``target``, ``outcome`` and ``time_at_risk`` are required. Every population rule
    has a default, and the attrition of every rule is reported with the extracted data.

    Whether the outcome is modelled as binary over the window or as time-to-event is
    chosen by the model (for example ``LogisticRegression`` or ``CoxRegression``), not
    here: both use the same labelled population.

    The rules run in this order, and each removes entries (one person can have several):

    1. Entries that do not fall inside an observation period are removed.
    2. When ``start_date`` or ``end_date`` is given, entries whose index date falls
       outside ``[start_date, end_date]`` (both ends included) are removed.
    3. ``first_entry_only``: all but each person's first entry are removed. This runs
       before the other rules, so a person whose first entry fails a later rule is
       removed entirely.
    4. ``min_prior_observation``: entries with fewer days of continuous observation
       before the index date are removed.
    5. ``prior_outcome``: entries with an outcome on or after day
       ``-prior_outcome_lookback`` and before the first day at risk are removed. The
       lookback counts back from the index date, and both bounds are included. An
       outcome between the index date and the first day at risk also removes the entry,
       as in R PatientLevelPrediction; a diagnostic counts these removals.
    6. Entries with no day at risk inside the observation period are removed.
    7. ``incomplete_follow_up``: the follow-up rule, see below.

    The end of follow-up is the earlier of the end of the observation period that
    contains the index date and the last day of the time-at-risk. ``follow_up_complete``
    in the population table is true when the whole time-at-risk is observed. prognos does
    not read the death table, and neither do R PatientLevelPrediction and CohortMethod:
    follow-up ends when the observation period ends. Where the observation period ends
    at death, death is treated as censoring, and survival models estimate the risk in
    the absence of death; competing risks are not modelled. Some CDMs end the
    observation period up to 60 days after death (the THEMIS convention for health
    record data), so a person who dies can count as followed without the outcome for up
    to 60 days. To predict death, use a death cohort as the outcome.

    The follow-up rule takes one of three values:

    - ``"keep"`` (default): keep everyone with at least one day at risk. A binary model
      counts an unobserved outcome as no outcome, which biases risk downward when many
      people leave early; `prognos.develop` warns above 5% incomplete follow-up.
    - ``"drop"``: keep only people observed for the whole window.
    - ``"drop_non_outcomes"``: keep people observed for the whole window and people with
      an outcome. This is R PatientLevelPrediction's rule; it biases risk upward.

    Only ``"keep"`` is allowed for survival models, which censor at the end of
    follow-up instead of dropping people based on future observation.

    Args:
        target: The people to predict for. Cohort entry is the index date.
        outcome: The event to predict. Only the outcome cohort's entry dates are used.
        time_at_risk: The window in which the outcome counts.
        first_entry_only: Keep only each person's first entry into the target cohort.
            With repeated entries one event would be counted several times.
        min_prior_observation: Days of continuous observation required before the index
            date. Without history, a person looks healthy to 365-day covariate windows.
        prior_outcome: Whether to remove entries with the outcome before the first day
            at risk.
        prior_outcome_lookback: How many days back from the index date to look for a
            prior outcome: ``30`` covers days -30 to -1, both included. ``None`` means
            all available history. R PatientLevelPrediction's ``priorOutcomeLookback``
            leaves out the first of those days, so its 30 is 29 here.
        incomplete_follow_up: What to do with people not observed for the whole window.
        start_date: Optional inclusive earliest index date (ISO ``"YYYY-MM-DD"`` or
            `datetime.date`). Entries with an earlier index date are removed before
            ``first_entry_only`` is applied.
        end_date: Optional inclusive latest index date (ISO ``"YYYY-MM-DD"`` or
            `datetime.date`). Entries with a later index date are removed before
            ``first_entry_only`` is applied.
        name: A label for reports.

    Raises:
        SpecError: If a value is out of range.

    Example:
        >>> import prognos as pg
        >>> problem = pg.Problem(
        ...     target=pg.Cohort(1),
        ...     outcome=pg.Cohort(3),
        ...     time_at_risk=pg.TimeAtRisk(1, 365),
        ... )
    """

    target: Cohort
    outcome: Cohort
    time_at_risk: TimeAtRisk
    first_entry_only: bool = True
    min_prior_observation: int = 365
    prior_outcome: PriorOutcomeRule = "exclude"
    prior_outcome_lookback: int | None = None
    incomplete_follow_up: FollowUpRule = "keep"
    start_date: str | _dt.date | None = field(default=None, metadata={"omit_if_default": True})
    end_date: str | _dt.date | None = field(default=None, metadata={"omit_if_default": True})
    name: str | None = None

    def __post_init__(self) -> None:
        for field_name in ("target", "outcome"):
            value = getattr(self, field_name)
            if not isinstance(value, Cohort):
                _fail(
                    "Problem",
                    field_name,
                    "must be a Cohort",
                    "The problem is defined by cohorts.",
                    "Wrap the cohort id in pg.Cohort(...).",
                    value,
                )
        if not isinstance(self.time_at_risk, TimeAtRisk):
            _fail(
                "Problem",
                "time_at_risk",
                "must be a TimeAtRisk",
                "The window in which the outcome counts needs both bounds and anchors.",
                "Pass pg.TimeAtRisk(start, end).",
                self.time_at_risk,
            )
        _check_bool("Problem", "first_entry_only", self.first_entry_only)
        _check_int("Problem", "min_prior_observation", self.min_prior_observation, minimum=0)
        _check_choice("Problem", "prior_outcome", self.prior_outcome, _PRIOR_OUTCOME_RULES)
        if self.prior_outcome_lookback is not None:
            _check_int("Problem", "prior_outcome_lookback", self.prior_outcome_lookback, minimum=0)
            if self.prior_outcome == "keep":
                raise SpecError(
                    message(
                        "prior_outcome_lookback is set but prior_outcome is 'keep'.",
                        "When prior_outcome='keep', prior outcomes are not excluded, so a "
                        "lookback window has no effect.",
                        "Use prior_outcome='exclude', or leave prior_outcome_lookback as None.",
                        self.prior_outcome_lookback,
                    )
                )
        _check_choice(
            "Problem", "incomplete_follow_up", self.incomplete_follow_up, _FOLLOW_UP_RULES
        )
        start = _check_optional_date("Problem", "start_date", self.start_date)
        end = _check_optional_date("Problem", "end_date", self.end_date)
        if start is not None and end is not None and end < start:
            raise SpecError(
                message(
                    f"Problem.end_date ({end}) is before Problem.start_date ({start}).",
                    "The study period must contain at least one calendar day.",
                    "Swap start_date and end_date, or widen the window.",
                    {"start_date": start, "end_date": end},
                )
            )
        object.__setattr__(self, "start_date", start)
        object.__setattr__(self, "end_date", end)
        _check_optional_text("Problem", "name", self.name)

    def to_json(self) -> str:
        """Return the problem as versioned JSON, including any cohort definitions."""
        from prognos._codec import to_json

        return to_json(self, kind="problem")

    @classmethod
    def from_json(cls, text: str) -> Problem:
        """Rebuild a problem from `to_json` output.

        Args:
            text: JSON text, not a path.

        Raises:
            SpecError: If the text is not a problem, or its schema version is unknown.
        """
        from prognos._codec import from_json

        return from_json(text, cls, kind="problem")


def check_survival_follow_up(problem: Problem) -> None:
    """Refuse non-``"keep"`` follow-up rules for survival models.

    Args:
        problem: The prediction problem to check.

    Raises:
        SpecError: If ``problem.incomplete_follow_up`` is not ``"keep"``.
    """
    if problem.incomplete_follow_up != "keep":
        raise SpecError(
            message(
                "Survival models require incomplete_follow_up='keep'.",
                "Dropping people without the outcome who leave early breaks survival "
                "censoring and biases the estimated risk.",
                "Use incomplete_follow_up='keep' on Problem, which censors each person "
                "at the end of their follow-up.",
                problem.incomplete_follow_up,
            )
        )
