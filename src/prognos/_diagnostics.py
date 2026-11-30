"""Design diagnostics: checks on a prediction problem before any model is fitted.

Every threshold is in ``_LIMITS``, the one table of this module, with its source. Where
the literature gives a number it is used; where it does not, the threshold is a prognos
convention and says so. The same table in words:

| Check and limit | Value | Source |
|---|---|---|
| `events_per_parameter`: low below | 10 outcomes/covariate | PROBAST 4.1 (Moons 2019); warns |
| `events_per_parameter`: pass when | Riley criteria (i), (ii) | Riley et al. 2020 |
| `riley`: shrinkage at least | 0.9 | Riley et al. 2020, (i) |
| `riley`: optimism in R-squared at most | 0.05 | Riley et al. 2020, (ii) |
| `riley`: anticipated Nagelkerke R² | 0.15 (15% of the maximum) | Riley et al. 2020 |
| `overall_risk`: warn above margin | 0.05 | Riley et al. 2020, (iii) |
| `test_outcomes`: fail below | 100 outcomes | Collins et al. 2016; PROBAST |
| `test_outcomes`: warn below | 200 outcomes | Collins et al. 2016 |
| `incomplete_share`: warn above | 5% | `develop` warning |
| `observed_history`: warn above | 5% | prognos convention |
| `outcome_on_first_day`: warn above | 5%, or twice an even spread if larger | prognos convention |
| `outcome_before_risk`: warn above | 5% of the outcomes | prognos convention |

Only one check can fail: fewer than 100 outcomes in the test set. The number of outcomes
per candidate covariate warns and never fails, because large-scale penalised regression
routinely has far fewer than the criteria ask for (the user's decision, ADR 0014).

No count of entries or people between 1 and 4 is ever shown in a message or a value,
because diagnostics are shared between sites. A share, or any number computed from a
count, is shown only if the count and its complement are each zero or at least 5, the
rule of ``prognos._export.suppress_attrition``.
"""

from __future__ import annotations

import html
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from prognos._data import PredictionData, index_day_analyses
from prognos._errors import DataError, SpecError, expect, message
from prognos._export import safe_count
from prognos._split import Partition
from prognos.extend import OutcomeType
from prognos.preprocessing import PreprocessingStep, RemoveRareCovariates

if TYPE_CHECKING:
    import pyarrow as pa
    from numpy.typing import NDArray

__all__ = ["Check", "Diagnostics", "diagnose", "validation_outcomes"]

Status = Literal["pass", "warn", "fail"]


@dataclass(frozen=True, slots=True)
class _Limit:
    """One row of the threshold table."""

    value: float
    source: str


_LIMITS: dict[str, _Limit] = {
    "events_per_parameter.low_below": _Limit(10.0, "PROBAST item 4.1 (Moons et al. 2019)"),
    "riley.shrinkage": _Limit(0.9, "Riley et al. 2020, criterion (i)"),
    "riley.optimism": _Limit(0.05, "Riley et al. 2020, criterion (ii)"),
    "riley.r2_fraction": _Limit(0.15, "Riley et al. 2020, without an earlier model"),
    "overall_risk.margin": _Limit(0.05, "Riley et al. 2020, criterion (iii)"),
    "test_outcomes.fail_below": _Limit(100.0, "Collins et al. 2016; PROBAST item 4.1"),
    "test_outcomes.warn_below": _Limit(200.0, "Collins et al. 2016"),
    "incomplete_share.warn_above": _Limit(0.05, "develop's warning (ADR 0014)"),
    "observed_history.warn_above": _Limit(0.05, "prognos convention (ADR 0014 item 10)"),
    "outcome_on_first_day.warn_above": _Limit(0.05, "prognos convention"),
    "outcome_on_first_day.spread_multiple": _Limit(2.0, "prognos convention"),
    "outcome_before_risk.warn_above": _Limit(0.05, "prognos convention (F006)"),
}
"""The thresholds of every check, with their sources. See the module docstring."""


def _limit(name: str) -> float:
    return _LIMITS[name].value


_MIN_COUNT = 5
"""The smallest count shown, the default minimum cell count of every export."""

_Z = 1.959963984540054
"""The 97.5% quantile of the standard normal distribution."""

_OUTCOME_BEFORE_RISK_STEP = "outcome_before_risk"
"""The attrition step that counts entries removed for an outcome between the index date and
the first day at risk."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Check:
    """The outcome of one diagnostic check.

    Attributes:
        id: A stable identifier, such as ``"sample_size.events_per_parameter"``,
            ``"follow_up.incomplete_share"``, ``"population.outcome_before_risk"`` or
            ``"covariates.observed_history"``.
        status: ``"pass"``, ``"warn"`` or ``"fail"``.
        message: What was found and what to do about it.
        value: The number the check is based on, if there is one.
    """

    id: str
    status: Literal["pass", "warn", "fail"]
    message: str
    value: float | None = None


_ORDER = {"fail": 0, "warn": 1, "pass": 2}


class Diagnostics:
    """The diagnostic checks for one problem on one database.

    Produced by `diagnose`. It holds aggregates only, and no count below 5, so it
    can be shared.

    Example:
        >>> import prognos as pg
        >>> diagnostics = pg.diagnose(data)  # doctest: +SKIP
        >>> diagnostics.ok  # doctest: +SKIP
    """

    __slots__ = ("_checks", "_title")

    _checks: tuple[Check, ...]
    _title: str

    @classmethod
    def _create(cls, checks: Sequence[Check], *, title: str = "Design diagnostics") -> Diagnostics:
        """Wrap a sequence of checks. Used by `diagnose` and `check`."""
        self = object.__new__(cls)
        object.__setattr__(self, "_checks", tuple(checks))
        object.__setattr__(self, "_title", title)
        return self

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("Diagnostics are immutable.")

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Diagnostics) and self._checks == other._checks

    __hash__ = None  # type: ignore[assignment]

    @property
    def checks(self) -> Sequence[Check]:
        """Every check that was run."""
        return self._checks

    @property
    def ok(self) -> bool:
        """True if no check failed."""
        return all(check.status != "fail" for check in self._checks)

    @property
    def failures(self) -> tuple[Check, ...]:
        """All checks with status ``"fail"``."""
        return tuple(c for c in self._checks if c.status == "fail")

    @property
    def warnings(self) -> tuple[Check, ...]:
        """All checks with status ``"warn"``."""
        return tuple(c for c in self._checks if c.status == "warn")

    def check(self, check_id: str) -> Check:
        """Return one check by its ``id``.

        Raises:
            KeyError: If no check with ``check_id`` was run.
        """
        for item in self._checks:
            if item.id == check_id:
                return item
        available = ", ".join(c.id for c in self._checks) or "none"
        raise KeyError(
            message(
                f"No diagnostic check with id {check_id!r}.",
                f"Available checks: {available}.",
                "Pass one of the check ids from diagnostics.checks.",
                check_id,
            )
        )

    def __arrow_c_stream__(self, requested_schema: object = None) -> object:
        """Export the checks via the Arrow C Stream PyCapsule interface."""
        return self.to_arrow().__arrow_c_stream__(requested_schema)

    def to_arrow(self) -> pa.Table:
        """Return the checks as a table, one row each.

        Columns: ``id``, ``status``, ``message`` and ``value``.
        """
        import pyarrow as pa

        fields: list[pa.Field[Any]] = [
            pa.field("id", pa.string()),
            pa.field("status", pa.string()),
            pa.field("message", pa.string()),
            pa.field("value", pa.float64()),
        ]
        schema = pa.schema(fields)
        return pa.table(
            {
                "id": [c.id for c in self._checks],
                "status": [c.status for c in self._checks],
                "message": [c.message for c in self._checks],
                "value": [c.value for c in self._checks],
            },
            schema=schema,
        )

    def _sorted(self) -> list[Check]:
        return sorted(self._checks, key=lambda c: _ORDER[c.status])

    def _heading(self) -> str:
        failed = sum(c.status == "fail" for c in self._checks)
        warned = sum(c.status == "warn" for c in self._checks)
        return (
            f"{self._title}: {len(self._checks)} checks, {failed} failed, {warned} with a warning"
        )

    def __str__(self) -> str:
        """Return the checks as plain text, failures first."""
        lines = [self._heading()]
        for check in self._sorted():
            value = "" if check.value is None else f" (value {_format_value(check.value)})"
            lines.append(f"  [{check.status}] {check.id}{value}")
            lines.append(f"      {check.message}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"Diagnostics(checks={len(self._checks)}, ok={self.ok})"

    def _repr_html_(self) -> str:
        rows = "".join(
            "<tr>"
            f"<td>{html.escape(c.status)}</td>"
            f"<td>{html.escape(c.id)}</td>"
            f"<td>{'' if c.value is None else html.escape(_format_value(c.value))}</td>"
            f"<td>{html.escape(c.message)}</td>"
            "</tr>"
            for c in self._sorted()
        )
        return (
            f"<p>{html.escape(self._heading())}</p>"
            "<table><thead><tr><th>status</th><th>check</th><th>value</th><th>message</th>"
            f"</tr></thead><tbody>{rows}</tbody></table>"
        )


def diagnose(
    data: PredictionData,
    partition: Partition | None = None,
    *,
    preprocessing: Sequence[PreprocessingStep] | None = None,
    outcome_type: OutcomeType = "binary",
) -> Diagnostics:
    """Check a problem's design on the extracted data.

    The checks cover sample size (events against the number of candidate predictors, and
    the size needed to estimate overall risk), the share of people with incomplete
    follow-up, whether covariate windows reach beyond people's observed history, how
    often the outcome falls on the first day at risk, how many entries were removed for
    an outcome between the index date and the first day at risk, and the PROBAST items
    that can be read from the data.

    The checks, by id. *n* is the number of entries, *E* the number with the outcome,
    *phi* = *E* / *n* the overall risk, and *p* the number of candidate covariates:

    - ``sample_size.events_per_parameter``: *E* / *p*. It passes when *n* meets
      criteria (i) and (ii) of Riley et al. 2020 (BMJ 368:m441) for a binary outcome,
      with the conservative anticipated Cox-Snell R-squared they recommend when nothing
      is known, ``R2 = 0.15 * max_R2`` (a Nagelkerke R-squared of 0.15), where
      ``max_R2 = 1 - exp(2 * (E ln(phi) + (n - E) ln(1 - phi)) / n)``. Criterion (i),
      expected shrinkage at least ``S = 0.9``:
      ``n >= p / ((S - 1) ln(1 - R2 / S))``. Criterion (ii), optimism in Nagelkerke
      R-squared at most ``delta = 0.05``: the same formula with
      ``S = R2 / (R2 + delta * max_R2)``. Otherwise it warns; it never fails. Below 10
      events per candidate covariate the message cites PROBAST item 4.1 (Moons et al.
      2019, Ann Intern Med 170:W1). The criteria were derived for unpenalised
      regression (see also Riley et al. 2021, J Clin Epidemiol 132:88). With
      ``preprocessing``, *p* is the number of covariates the preprocessing leaves when
      it is fitted on the training set (the whole population without a partition),
      indicators added by ``Impute`` included. Without it, *p* is every covariate
      extracted, or with a partition those that the default ``RemoveRareCovariates``
      threshold keeps in the training set.
    - ``sample_size.overall_risk``: criterion (iii) of Riley et al. 2020, the overall
      risk estimated to within an absolute margin of 0.05 with 95% confidence,
      ``n >= (1.96 / 0.05)^2 phi (1 - phi)``. The value is the margin reached,
      ``1.96 sqrt(phi (1 - phi) / n)``; above 0.05 it warns. For a rare outcome this
      margin is loose; the message gives the margin relative to the risk too.
    - ``sample_size.test_outcomes`` (only with a partition that has a test set): the
      number of test entries with the outcome. At least 100 are needed to validate a
      model and 200 are preferable (Collins et al. 2016, Stat Med 35:214); PROBAST
      item 4.1 rates fewer than 100 as high risk of bias. Below 100 it fails, below
      200 it warns.
    - ``follow_up.incomplete_share``: the share of entries with at least one day at
      risk that are not observed for the whole time-at-risk, counted before the
      follow-up rule (from the attrition when it has the ``incomplete_follow_up``
      step, otherwise from the population). Above 5% it warns, the threshold of
      ``develop``'s warning. The three rules: ``"keep"`` keeps everyone and counts an
      unobserved outcome as none, which under-estimates risk for people who leave
      alive (by about half the share who leave, when leaving is random) and is exact
      when leaving is death; ``"drop"`` removes everyone not observed for the whole
      time-at-risk, which is unbiased when leaving depends only on covariates in the
      model but under-estimates risk when the outcome itself ends observation;
      ``"drop_non_outcomes"`` removes only people who left without the outcome (R
      PatientLevelPrediction's rule), which over-estimates risk (Reps et al. 2021, BMC
      Med Inform Decis Mak 21:43).
    - ``covariates.observed_history``: the longest bounded lookback *L* of the
      covariates (the largest ``-window_start`` in the covariate reference and the
      covariate specification), and the share of entries whose
      ``days_of_prior_observation`` is below *L*: their covariates read days before
      their observed history began, so an absent record is not evidence of absence.
      Above 5% it warns.
    - ``covariates.index_day`` (only when a covariate analysis has
      ``allow_index_day=True`` and the time-at-risk starts on the index day): the
      analyses that read the index day, on which the outcome can already occur. It
      always warns: the check cannot know whether what they read is known when the
      prediction is made, so it asks the reader to confirm it.
    - ``population.outcome_on_first_day``: the share of entries with the outcome whose
      outcome falls on the first day at risk. A spike there suggests the outcome was
      already present, or recorded with the target entry, at the time of prediction.
      It warns above 5%, or above twice the share expected if outcomes were spread
      evenly over a time-at-risk of *L* days (``2 / L``), whichever is larger.
    - ``population.outcome_before_risk``: entries removed for an outcome between the
      index date and the first day at risk. It is read from the attrition step
      ``outcome_before_risk`` and left out when the attrition has no such step (data
      supplied through ``from_arrow``). It warns when the removed entries exceed 5% of
      the outcomes counted plus the removed entries. With ``prior_outcome="keep"``
      nobody is removed and the check says so.

    PROBAST (Wolff et al. 2019, Ann Intern Med 170:51) items read from the data: 2.1
    (predictors assessed the same way for all: ``covariates.observed_history``), 3.4
    and 4.6 (outcome determined the same way for all, and censoring handled:
    ``follow_up.incomplete_share``), 3.6 (time between predictor assessment and outcome:
    ``population.outcome_on_first_day``), 4.1 (enough participants with the outcome:
    the three ``sample_size`` checks) and 4.3 (all enrolled participants included:
    ``follow_up.incomplete_share`` under the drop rules and
    ``population.outcome_before_risk``). Items that cannot be judged from the data: 1.1
    and 1.2 (data source and inclusions), 2.2 and 2.3 (predictors blind to the outcome
    and available at prediction time; prognos enforces both by construction, since
    covariate windows end before the time-at-risk), 3.1, 3.2, 3.3 and 3.5 (how the
    outcome is defined and determined), 4.2, 4.4, 4.5 and 4.9 (handling of predictors,
    missing data, selection and the final model), and 4.7 and 4.8 (performance
    measures and optimism, which ``evaluate`` reports after fitting).

    Args:
        data: The extracted data.
        partition: The test set and folds. When given, the sample-size checks count the
            people with the outcome in the training set only, and the covariates left
            after rare covariates are removed. Without it they count the whole
            population and every covariate.
        preprocessing: The preprocessing the model will be fitted with, as given to
            ``fit`` or ``develop``. When given, the candidate covariates are those it
            leaves after being fitted on the training rows, which is exact for any
            steps, at the cost of building the training matrix once. Steps that draw
            random numbers get the seed 0.
        outcome_type: ``"binary"`` (default) or ``"survival"``. Under ``"survival"``,
            incomplete follow-up is treated as censoring rather than bias.

    Returns:
        The diagnostics. They are also attached to every development result, and
        ``develop`` warns for each failed check.

    Raises:
        SpecError: If ``data`` is not prediction data or ``partition`` not a partition.
        DataError: If the partition refers to rows that are not in the population, or
            the preprocessing cannot be fitted.

    Example:
        >>> import prognos as pg
        >>> print(pg.diagnose(data))  # doctest: +SKIP
    """
    expect(data, PredictionData, function="diagnose", argument="data")
    if preprocessing is not None:
        if isinstance(preprocessing, (str, bytes)) or not isinstance(preprocessing, Sequence):
            raise SpecError(
                message(
                    "preprocessing must be a sequence of PreprocessingStep objects.",
                    "Pass a list or tuple of steps to run before measuring candidate covariates.",
                    "Wrap a single step in a list, e.g. preprocessing=[RemoveRareCovariates()].",
                    type(preprocessing).__name__,
                )
            )
        for step in preprocessing:
            expect(step, PreprocessingStep, function="diagnose", argument="preprocessing")
    if outcome_type not in ("binary", "survival"):
        raise SpecError(
            message(
                f"Unknown outcome_type: {outcome_type!r}.",
                "diagnose supports 'binary' or 'survival' outcome diagnostics.",
                "Pass outcome_type='binary' (default) or outcome_type='survival'.",
                outcome_type,
            )
        )
    return diagnose_for_outcome(
        data, partition, preprocessing=preprocessing, outcome_type=outcome_type
    )


def _row_positions(
    pop_row_ids: NDArray[np.int64], query_ids: NDArray[np.int64]
) -> NDArray[np.int64]:
    """Resolve ``query_ids`` (``row_id`` values) to 0-based positions in ``population``."""
    if query_ids.size == 0:
        return np.zeros(0, dtype=np.int64)
    n = pop_row_ids.size
    if np.array_equal(pop_row_ids, np.arange(n, dtype=np.int64)):
        if int(np.min(query_ids)) < 0 or int(np.max(query_ids)) >= n:
            raise DataError(
                message(
                    "The partition refers to rows that are not in the population.",
                    "A partition assigns the row_id of the data it was made from.",
                    "Pass the partition made by split from this data.",
                    (int(np.min(query_ids)), int(np.max(query_ids))),
                )
            )
        return query_ids
    order = np.argsort(pop_row_ids, kind="stable")
    sorted_pop = pop_row_ids[order]
    if sorted_pop.size == 0:
        raise DataError(
            message(
                "The partition refers to rows that are not in the population.",
                "A partition assigns the row_id of the data it was made from.",
                "Pass the partition made by split from this data.",
                (int(np.min(query_ids)), int(np.max(query_ids))),
            )
        )
    idx = np.clip(np.searchsorted(sorted_pop, query_ids), 0, sorted_pop.size - 1)
    if not bool(np.all(sorted_pop[idx] == query_ids)):
        missing = query_ids[sorted_pop[idx] != query_ids]
        raise DataError(
            message(
                "The partition refers to rows that are not in the population.",
                "A partition assigns the row_id of the data it was made from.",
                "Pass the partition made by split from this data.",
                (int(np.min(missing)), int(np.max(missing))),
            )
        )
    return order[idx]


def diagnose_for_outcome(
    data: PredictionData,
    partition: Partition | None = None,
    *,
    preprocessing: Sequence[PreprocessingStep] | None = None,
    outcome_type: OutcomeType = "binary",
    n_post_preprocessing: int | None = None,
) -> Diagnostics:
    """Return design diagnostics tailored to ``outcome_type`` (internal)."""
    if partition is not None:
        expect(partition, Partition, function="diagnose", argument="partition")
    population = data.population
    n = population.num_rows
    pop_row_ids = np.asarray(population.column("row_id").to_numpy(zero_copy_only=False), np.int64)
    outcome = _bool_column(population, "outcome")
    train_ids: NDArray[np.int64] | None = None
    train_pos: NDArray[np.int64] | None = None
    test_pos: NDArray[np.int64] | None = None
    if partition is not None:
        everything = np.asarray(partition.to_arrow().column("row_id").to_numpy(), np.int64)
        _row_positions(pop_row_ids, everything)
        train_ids = np.asarray(partition.train, dtype=np.int64)
        train_pos = _row_positions(pop_row_ids, train_ids)
        test_pos = _row_positions(pop_row_ids, np.asarray(partition.test, dtype=np.int64))
    # The population's outcome count is shown by other checks, so a training count next
    # to it would reveal the count outside the training set (or unused rows) by subtraction.
    hide = False
    if train_pos is not None:
        e_pop = int(outcome.sum())
        e_train = int(outcome[train_pos].sum())
        ne_pop = n - e_pop
        ne_train = int(train_pos.size) - e_train
        outside = e_pop - e_train
        without_outside = ne_pop - ne_train
        hide = _small(outside) or _small(without_outside)
        if not hide and test_pos is not None and test_pos.size > 0:
            e_test = int(outcome[test_pos].sum())
            ne_test = int(test_pos.size) - e_test
            e_unused = e_pop - e_train - e_test
            ne_unused = ne_pop - ne_train - ne_test
            hide = _small(e_unused) or _small(ne_unused) or _small(e_unused + ne_unused)
    checks = [
        _events_per_parameter(
            data,
            outcome,
            train_ids,
            train_pos=train_pos,
            pop_row_ids=pop_row_ids,
            hide_counts=hide,
            preprocessing=preprocessing,
            n_post_preprocessing=n_post_preprocessing,
        ),
        _overall_risk(outcome, train_pos, hide_counts=hide),
    ]
    if test_pos is not None and test_pos.size:
        checks.append(_test_outcomes(outcome, test_pos))
    checks += [
        _incomplete_follow_up(data, outcome_type=outcome_type),
        _observed_history(data),
        _outcome_on_first_day(data, outcome),
    ]
    before_risk = _outcome_before_risk(data, outcome)
    if before_risk is not None:
        checks.append(before_risk)
    index_day = _index_day(data)
    if index_day is not None:
        checks.append(index_day)
    return Diagnostics._create(checks)


def _index_day(data: PredictionData) -> Check | None:
    """Return the warning for analyses that were allowed to read the index day, if any."""
    names = index_day_analyses(data.problem, data.covariates)
    if not names:
        return None
    listed = ", ".join(names)
    return Check(
        id="covariates.index_day",
        status="warn",
        message=(
            f"These covariate analyses read the index day, which is also the first day "
            f"at risk: {listed}. They were allowed to (allow_index_day=True). Make sure "
            "that what they read is known when the prediction is made, such as the type "
            "of surgery in a cohort of surgeries; a record made on the index day because "
            "the outcome had happened would give the outcome to the model."
        ),
        value=float(len(names)),
    )


# --- Small counts ---------------------------------------------------------------------


def _small(count: int) -> bool:
    """Return whether a count may not be shown: above zero and below the minimum."""
    return 0 < count < _MIN_COUNT


def _shown(part: int, total: int) -> bool:
    """Return whether a share ``part / total`` may be shown.

    The total is usually known from the attrition, so the part and the rest are each
    recoverable from the share; both must be zero or at least the minimum.
    """
    return total > 0 and not _small(part) and not _small(total - part)


def _percent(share: float) -> str:
    return f"{100 * share:.1f}%"


def _format_value(value: float) -> str:
    if math.isfinite(value) and value == int(value):
        return str(int(value))
    return f"{value:.4g}"


def _filled(column: Any, fill: object) -> NDArray[Any]:  # noqa: ANN401
    """Return an Arrow column as a NumPy array, with missing values replaced by ``fill``."""
    filled: Any = column.fill_null(fill)
    return np.asarray(filled.to_numpy(zero_copy_only=False))


def _bool_column(table: pa.Table, name: str) -> NDArray[np.bool_]:
    return _filled(table.column(name), False).astype(bool)


# --- Sample size ----------------------------------------------------------------------


def _left_by_preprocessing(
    data: PredictionData,
    outcome: NDArray[np.bool_],
    train: NDArray[np.int64] | None,
    preprocessing: Sequence[PreprocessingStep],
    *,
    train_pos: NDArray[np.int64] | None = None,
    pop_row_ids: NDArray[np.int64] | None = None,
) -> int:
    """Count the covariates that the preprocessing leaves, fitted on the training rows."""
    from prognos._fitting import fit_steps
    from prognos._seeds import derive_seed
    from prognos.extend import Features, TrainingData

    population = data.population
    if pop_row_ids is None:
        pop_row_ids = np.asarray(
            population.column("row_id").to_numpy(zero_copy_only=False), np.int64
        )
    if train is None:
        rows = pop_row_ids
        pos = np.arange(population.num_rows, dtype=np.int64)
    else:
        sort_idx = np.argsort(train, kind="stable")
        rows = np.asarray(train, dtype=np.int64)[sort_idx]
        pos = _row_positions(pop_row_ids, rows) if train_pos is None else train_pos[sort_idx]
    covariate_data = data.covariate_data
    features = Features.from_csr(
        covariate_data.to_csr(row_ids=rows), covariate_data.reference, row_ids=rows
    )
    days = _filled(population.column("days_at_risk"), 1).astype(np.int64)
    training = TrainingData(
        features=features,
        outcome=outcome[pos],
        days_at_risk=days[pos],
        validation=None,
        seed=derive_seed(0, "fit.final.preprocessing"),
        threads=1,
    )
    _, transformed = fit_steps(tuple(preprocessing), training)
    return int(transformed.shape[1])


def _candidate_covariates(
    data: PredictionData,
    train: NDArray[np.int64] | None,
    *,
    pop_row_ids: NDArray[np.int64] | None = None,
) -> int:
    """Count the candidate covariates: all of them, or those left after rare removal."""
    reference = data.covariate_data.reference
    if train is None:
        return int(reference.num_rows)
    ids = np.asarray(reference.column("covariate_id").to_numpy(zero_copy_only=False), np.int64)
    if ids.size == 0 or train.size == 0:
        return 0
    long = data.covariate_data.to_arrow()
    rows = np.asarray(long.column("row_id").to_numpy(zero_copy_only=False), np.int64)
    covariate = np.asarray(long.column("covariate_id").to_numpy(zero_copy_only=False), np.int64)
    values = _filled(long.column("value"), 0.0).astype(np.float64)
    keep = np.isin(rows, train) & (values != 0)
    if not bool(np.any(keep)):
        return 0
    kept_rows = rows[keep]
    row_pos = _row_positions(pop_row_ids, kept_rows) if pop_row_ids is not None else kept_rows
    column = np.searchsorted(ids, covariate[keep])
    pairs = np.unique(row_pos * ids.size + column)
    counts = np.bincount(pairs % ids.size, minlength=ids.size)
    min_fraction = float(RemoveRareCovariates().min_fraction)
    return int(np.sum(counts >= min_fraction * train.size))


def _riley_size(n: int, events: int, p: int) -> int | None:
    """Return the size needed by Riley et al.'s criteria (i) and (ii), or None if unknown.

    The anticipated Cox-Snell R-squared is 15% of its maximum, which Riley et al. 2020
    recommend when no earlier model is known.
    """
    if n == 0 or events in (0, n):
        return None
    if p == 0:
        return 0
    phi = events / n
    log_null = events * math.log(phi) + (n - events) * math.log(1 - phi)
    max_r2 = 1 - math.exp(2 * log_null / n)
    r2 = _limit("riley.r2_fraction") * max_r2
    shrinkage = _limit("riley.shrinkage")
    delta = _limit("riley.optimism")
    sizes = []
    for s in (shrinkage, r2 / (r2 + delta * max_r2)):
        sizes.append(p / ((s - 1) * math.log(1 - r2 / s)))
    return math.ceil(max(sizes))


def _events_per_parameter(
    data: PredictionData,
    outcome: NDArray[np.bool_],
    train: NDArray[np.int64] | None,
    *,
    train_pos: NDArray[np.int64] | None = None,
    pop_row_ids: NDArray[np.int64] | None = None,
    hide_counts: bool = False,
    preprocessing: Sequence[PreprocessingStep] | None = None,
    n_post_preprocessing: int | None = None,
) -> Check:
    check_id = "sample_size.events_per_parameter"
    if train is None:
        rows = outcome
    else:
        if train_pos is None:
            pos_src = (
                pop_row_ids
                if pop_row_ids is not None
                else np.asarray(
                    data.population.column("row_id").to_numpy(zero_copy_only=False), np.int64
                )
            )
            train_pos = _row_positions(pos_src, train)
        rows = outcome[train_pos]
    n = int(rows.size)
    events = int(rows.sum())
    where = "in the training set" if train is not None else "in the population"
    if n_post_preprocessing is not None:
        p = int(n_post_preprocessing)
        which = f"candidate covariates left by the preprocessing fitted {where}"
    elif preprocessing is not None:
        p = _left_by_preprocessing(
            data, outcome, train, preprocessing, train_pos=train_pos, pop_row_ids=pop_row_ids
        )
        which = f"candidate covariates left by the preprocessing fitted {where}"
    elif train is not None:
        p = _candidate_covariates(data, train, pop_row_ids=pop_row_ids)
        which = (
            "candidate covariates left after removing rare covariates in the training set "
            "with the default threshold (RemoveRareCovariates, "
            f"min_fraction={RemoveRareCovariates().min_fraction}; the preprocessing was not "
            "given to diagnose)"
        )
    else:
        p = _candidate_covariates(data, train)
        which = "candidate covariates (every covariate extracted)"
    fix = (
        "The criteria were derived for unpenalised regression. Large-scale penalised "
        "regression, as used in most OHDSI studies, usually has far fewer outcomes per "
        "candidate covariate, so this check never fails; judge overfitting from the "
        "difference between training and test performance. Fewer candidate covariates or "
        "a larger population raise the number."
    )
    if p == 0:
        return Check(
            id=check_id,
            status="warn",
            message=f"There are no {which}, so a model can only predict the overall risk.",
            value=None,
        )
    low_below = _limit("events_per_parameter.low_below")
    epp = events / p
    required = _riley_size(n, events, p)
    # This check warns and never fails (the user's decision of 2026-11-15, ADR 0014).
    status: Status = "pass" if required is not None and n >= required else "warn"
    if hide_counts or not _shown(events, n):
        return Check(
            id=check_id,
            status=status,
            message=(
                f"Fewer than {_MIN_COUNT} entries {where}, or outside it, have, or lack, "
                "the outcome, so "
                f"the number of outcomes per candidate covariate is not shown ({p} {which}). "
                + ("" if status == "pass" else fix)
            ).strip(),
            value=None,
        )
    found = f"{events} entries with the outcome {where} for {p} {which}: {epp:.2f} per covariate."
    if required is None:
        riley = (
            "The size needed by Riley et al. 2020 cannot be computed without both entries "
            "with and without the outcome."
        )
    else:
        needed = math.ceil(required * events / n)
        riley = (
            f"Riley et al. 2020 (criteria i and ii: shrinkage at least 0.9 and optimism in "
            f"R-squared at most 0.05, assuming a Nagelkerke R-squared of 0.15) need at least "
            f"{required} entries, about {needed} with the outcome; there are {n}."
        )
    if status == "pass":
        verdict = "The sample size is adequate for this many candidate covariates."
    elif epp < low_below:
        verdict = (
            "PROBAST item 4.1 rates fewer than 10 outcomes per candidate covariate as high "
            "risk of bias from overfitting. " + fix
        )
    else:
        verdict = "Expect some overfitting. " + fix
    return Check(id=check_id, status=status, message=f"{found} {riley} {verdict}", value=epp)


def _overall_risk(
    outcome: NDArray[np.bool_], train: NDArray[np.int64] | None, *, hide_counts: bool = False
) -> Check:
    check_id = "sample_size.overall_risk"
    rows = outcome if train is None else outcome[train]
    n = int(rows.size)
    events = int(rows.sum())
    where = "training set" if train is not None else "population"
    limit = _limit("overall_risk.margin")
    if n == 0:
        return Check(
            id=check_id,
            status="warn",
            message=f"The {where} is empty, so the overall risk cannot be estimated.",
            value=None,
        )
    phi = events / n
    margin = _Z * math.sqrt(phi * (1 - phi) / n)
    needed = math.ceil((_Z / limit) ** 2 * phi * (1 - phi))
    status: Status = "pass" if margin <= limit else "warn"
    if hide_counts or not _shown(events, n):
        return Check(
            id=check_id,
            status=status,
            message=(
                f"Fewer than {_MIN_COUNT} entries in the {where}, or outside it, have, or "
                "lack, the outcome, "
                "so the precision of the overall risk is not shown."
                + (
                    ""
                    if status == "pass"
                    else " It is not estimated to within 0.05 (Riley et al. 2020, criterion "
                    "iii); use a larger population."
                )
            ),
            value=None,
        )
    relative = f" ({margin / phi:.1%} of the risk)" if phi > 0 else ""
    found = (
        f"The overall risk in the {where}, {_percent(phi)}, is estimated to within "
        f"{margin:.3f}{relative} with 95% confidence. Riley et al. 2020 (criterion iii) ask "
        f"for a margin of at most 0.05, which needs {needed} entries; there are {n}."
    )
    if status == "warn":
        advice = " Use a larger population."
    elif phi < 0.1:
        advice = " For an outcome this rare the margin is loose; judge the relative margin too."
    else:
        advice = ""
    return Check(id=check_id, status=status, message=found + advice, value=margin)


def _test_outcomes(outcome: NDArray[np.bool_], test: NDArray[np.int64]) -> Check:
    return _outcomes_to_validate_on(
        "sample_size.test_outcomes",
        int(outcome[test].sum()),
        "The test set has",
        "Fewer than 100 outcomes in the test set gives imprecise and possibly "
        "biased performance estimates (Collins et al. 2016; PROBAST item 4.1). Use a "
        "larger test fraction or population. Cross-validated performance uses more "
        "outcomes but is optimistic after tuning.",
    )


def validation_outcomes(n_outcomes: int) -> Check:
    """Return the check of how many outcomes an external validation has.

    The same limits as for a test set (fail below 100, warn below 200; Collins et al.
    2016). Used by ``validate``, which has no partition for `diagnose` to look at.
    """
    return _outcomes_to_validate_on(
        "sample_size.validation_outcomes",
        n_outcomes,
        "The validation population has",
        "Fewer than 100 outcomes gives imprecise and possibly biased performance "
        "estimates (Collins et al. 2016; PROBAST item 4.1), and too few to fit a "
        "recalibration slope: recalibrate with method='intercept', or validate on more "
        "people.",
    )


def _outcomes_to_validate_on(check_id: str, events: int, subject: str, on_fail: str) -> Check:
    if events < _limit("test_outcomes.fail_below"):
        status: Status = "fail"
    elif events < _limit("test_outcomes.warn_below"):
        status = "warn"
    else:
        status = "pass"
    advice = {
        "pass": "That is enough to validate the model (Collins et al. 2016).",
        "warn": "At least 100 are needed and 200 are preferable to validate a model "
        "(Collins et al. 2016); the metrics will have wide intervals.",
        "fail": on_fail,
    }[status]
    return Check(
        id=check_id,
        status=status,
        message=(
            f"{subject} {safe_count(events, minimum=_MIN_COUNT)} entries with the outcome. {advice}"
        ),
        value=None if _small(events) else float(events),
    )


# --- Follow-up and windows --------------------------------------------------------------

_RULES = {
    "keep": "Under the rule 'keep' these entries are kept and an outcome that was not observed "
    "counts as none, so a binary model under-estimates risk for people who left alive (by "
    "about half the share who leave, when leaving is random). Consider a time-to-event model "
    "such as CoxRegression, or a shorter time-at-risk (Reps et al. 2021).",
    "drop": "Under the rule 'drop' these entries were removed. That is unbiased when leaving "
    "depends only on covariates in the model, but under-estimates risk when the outcome itself "
    "ends observation, and it excludes enrolled people (PROBAST item 4.3). Consider a "
    "time-to-event model such as CoxRegression.",
    "drop_non_outcomes": "Under the rule 'drop_non_outcomes' the entries that left without the "
    "outcome were removed and those with the outcome kept, which over-estimates risk (Reps et "
    "al. 2021) and excludes enrolled people (PROBAST item 4.3). Use it only for parity with R; "
    "prefer 'keep' or a time-to-event model such as CoxRegression.",
}


def _incomplete_follow_up(data: PredictionData, *, outcome_type: OutcomeType = "binary") -> Check:
    check_id = "follow_up.incomplete_share"
    complete = _bool_column(data.population, "follow_up_complete")
    incomplete = int((~complete).sum())
    total = int(complete.size)
    steps = {step.step: step for step in data.attrition.steps}
    eligible = steps.get("time_at_risk")
    rule_step = steps.get("incomplete_follow_up")
    if (
        eligible is not None
        and rule_step is not None
        and eligible.entries is not None
        and rule_step.removed_entries is not None
    ):
        incomplete += rule_step.removed_entries
        total = eligible.entries
    rule = data.problem.incomplete_follow_up
    limit = _limit("incomplete_share.warn_above")
    if total == 0:
        return Check(
            id=check_id,
            status="pass",
            message="The population is empty, so there is no follow-up to check.",
            value=None,
        )
    share = incomplete / total
    if outcome_type == "survival" and rule == "keep":
        status: Status = "pass"
    else:
        status = "warn" if share > limit else "pass"
    if _shown(incomplete, total):
        found = (
            f"{_percent(share)} of the entries with at least one day at risk ({incomplete} of "
            f"{total}) are not observed for the whole time-at-risk."
        )
        value: float | None = share
    else:
        found = (
            f"Fewer than {_MIN_COUNT} entries with at least one day at risk are, or are not, "
            "observed for the whole time-at-risk, so the share is not shown."
        )
        value = None
    if outcome_type == "survival" and rule == "keep":
        advice = (
            "Entries with incomplete follow-up are censored at their last day at risk, "
            "which survival models account for."
            if incomplete
            else "Everyone is observed for the whole time-at-risk."
        )
    elif status == "pass":
        advice = (
            "That is at most 5%, so the follow-up rule matters little."
            if incomplete
            else "Everyone is observed for the whole time-at-risk."
        )
    else:
        advice = _RULES[rule]
    return Check(id=check_id, status=status, message=f"{found} {advice}", value=value)


def _longest_lookback(data: PredictionData) -> int | None:
    """Return the longest bounded lookback of the covariates, in days, or None."""
    starts = [
        int(s)
        for s in data.covariate_data.reference.column("window_start").to_pylist()
        if s is not None
    ]
    for analysis in data.covariates.analyses:
        window = getattr(analysis, "window", None)
        start = getattr(window, "start", None)
        if isinstance(start, int):
            starts.append(start)
    lookbacks = [-s for s in starts if s < 0]
    return max(lookbacks) if lookbacks else None


def _observed_history(data: PredictionData) -> Check:
    check_id = "covariates.observed_history"
    lookback = _longest_lookback(data)
    if lookback is None:
        return Check(
            id=check_id,
            status="pass",
            message=(
                "No covariate window has a bounded start, so no window reaches a fixed number "
                "of days back. Windows over all history read whatever history each person has."
            ),
            value=None,
        )
    column = data.population.column("days_of_prior_observation")
    n = data.population.num_rows
    if column.null_count == n and n > 0:
        return Check(
            id=check_id,
            status="warn",
            message=(
                f"The longest covariate window reaches {lookback} days back, but the population "
                "has no days_of_prior_observation, so it cannot be checked whether people were "
                "observed that long. Add the column, or set min_prior_observation to at least "
                f"{lookback} days."
            ),
            value=None,
        )
    prior = np.asarray(column.to_numpy(zero_copy_only=False), dtype=np.float64)
    known = ~np.isnan(prior)
    short = int(np.sum(prior[known] < lookback))
    total = int(known.sum())
    limit = _limit("observed_history.warn_above")
    if total == 0:
        return Check(
            id=check_id,
            status="pass",
            message="The population is empty, so there is no observed history to check.",
            value=None,
        )
    share = short / total
    status: Status = "warn" if share > limit else "pass"
    if _shown(short, total):
        found = (
            f"{_percent(share)} of the entries ({short} of {total}) have fewer than {lookback} "
            "days of observation before the index date, the longest covariate window."
        )
        value: float | None = share
    else:
        found = (
            f"Fewer than {_MIN_COUNT} entries have, or lack, {lookback} days of observation "
            "before the index date (the longest covariate window), so the share is not shown."
        )
        value = None
    if status == "pass":
        advice = (
            "Covariates read history that was observed for almost everyone."
            if short
            else "Covariates read only history that was observed."
        )
    else:
        advice = (
            "Their covariate windows begin before their observed history, so a missing record "
            "there is not evidence of absence (PROBAST item 2.1: predictors not assessed the "
            f"same way for all). Set min_prior_observation to at least {lookback} days, or "
            "shorten the covariate windows."
        )
    return Check(id=check_id, status=status, message=f"{found} {advice}", value=value)


# --- Outcome timing ---------------------------------------------------------------------


def _outcome_on_first_day(data: PredictionData, outcome: NDArray[np.bool_]) -> Check:
    check_id = "population.outcome_on_first_day"
    at_risk = _filled(data.population.column("days_at_risk"), 0).astype(np.int64)
    events = int(outcome.sum())
    first = int(np.sum(outcome & (at_risk == 1)))
    tar = data.problem.time_at_risk
    limit = _limit("outcome_on_first_day.warn_above")
    if tar.start_anchor == tar.end_anchor:
        length = tar.end - tar.start + 1
        limit = max(limit, _limit("outcome_on_first_day.spread_multiple") / length)
    if events == 0:
        return Check(
            id=check_id,
            status="pass",
            message="Nobody has the outcome, so there is no outcome timing to check.",
            value=None,
        )
    share = first / events
    status: Status = "warn" if share > limit else "pass"
    if _shown(first, events):
        found = (
            f"{_percent(share)} of the entries with the outcome ({first} of {events}) have it "
            "on the first day at risk."
        )
        value: float | None = share
    else:
        found = (
            f"Fewer than {_MIN_COUNT} entries with the outcome have it, or do not have it, on "
            "the first day at risk, so the share is not shown."
        )
        value = None
    if status == "pass":
        advice = f"That is at most {_percent(limit)}, no sign of a spike at the start."
    else:
        advice = (
            f"That is above {_percent(limit)}: the outcome may already be present, or be "
            "recorded together with the target entry, when the prediction is made (PROBAST "
            "item 3.6). Check the outcome cohort definition, or start the time-at-risk later."
        )
    return Check(id=check_id, status=status, message=f"{found} {advice}", value=value)


def _outcome_before_risk(data: PredictionData, outcome: NDArray[np.bool_]) -> Check | None:
    """Return the check, or None when the attrition does not count these removals."""
    check_id = "population.outcome_before_risk"
    steps = {step.step: step for step in data.attrition.steps}
    step = steps.get(_OUTCOME_BEFORE_RISK_STEP)
    if step is None:
        return None
    removed = step.removed_entries
    if removed is None:
        return Check(
            id=check_id,
            status="pass",
            message=(
                "The number of entries removed for an outcome between the index date and the "
                "first day at risk was suppressed in this data, so it cannot be checked."
            ),
            value=None,
        )
    if data.problem.prior_outcome == "keep":
        return Check(
            id=check_id,
            status="pass",
            message=(
                "With prior_outcome='keep' nobody is removed for an outcome before the first "
                "day at risk, so this is not counted. Such entries stay in the population "
                "and count as having no outcome unless it occurs again during the "
                "time-at-risk."
            ),
            value=None,
        )
    events = int(outcome.sum())
    limit = _limit("outcome_before_risk.warn_above")
    total = events + removed
    share = removed / total if total else 0.0
    status: Status = "warn" if share > limit else "pass"
    found = (
        f"{safe_count(removed, minimum=_MIN_COUNT)} entries were removed because the outcome "
        "occurred between the index date and the first day at risk."
    )
    if status == "pass":
        advice = "That is at most 5% of the outcomes, so it changes little."
    else:
        advice = (
            "That is more than 5% of the outcomes plus these entries: many people have the "
            "outcome before the prediction can be used, which may mean the target entry and "
            "the outcome are recorded together (PROBAST item 4.3: not all enrolled people are "
            "analysed). Check the cohort definitions first; starting the time-at-risk on "
            "day 0 keeps these outcomes but changes the question."
        )
    return Check(
        id=check_id,
        status=status,
        message=f"{found} {advice}",
        value=None if _small(removed) else float(removed),
    )
