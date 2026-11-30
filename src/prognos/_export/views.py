"""Shareable, small-cell-suppressed views of evaluations, developments and validations."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from prognos._errors import DataError, message
from prognos._export.suppression import (
    _SUMMARY_DEPENDENTS,
    _allowed,
    _allowed_split,
    _blank_rows,
    _variable,
    check_minimum,
    model_outcomes_withheld,
    suppress_across_tables,
    suppress_attrition,
    suppress_covariate_summary,
    suppress_levels,
)

if TYPE_CHECKING:
    import pyarrow as pa

    from prognos._analysis import DevelopmentResult
    from prognos._evaluation import Evaluation
    from prognos._validation import ValidationResult


RESULTS_VERSION = (1, 0)
"""The version of the results schema this module writes: ``prognos.results/1.0``."""


_RESULTS_SCHEMA = "prognos.results/{}.{}".format(*RESULTS_VERSION)


_PROVENANCE_SCHEMA = "prognos.provenance/1.0"


_SUPPRESSED = "suppressed"
"""The reason written on a metric row whose value was suppressed."""


Row = dict[str, Any]


def _blank(row: Row, names: Iterable[str]) -> None:
    for name in names:
        row[name] = None


@dataclass(frozen=True, slots=True)
class _Withheld:
    """What of one evaluation's own counts may not be shown.

    ``outcomes``: the number with the outcome, and with it every count and every value
    computed from counts in the evaluation's tables, since each one adds up to it.
    ``n``: the number of entries too.
    """

    n: bool = False
    outcomes: bool = False


def _own_counts_withheld(n: int | None, n_outcomes: int | None, min_cell_count: int) -> _Withheld:
    # Missing counts are those of an evaluation collected from an export that withheld them.
    if n is None or not _allowed(n, min_cell_count):
        return _Withheld(n=True, outcomes=True)
    if n_outcomes is None:
        return _Withheld(outcomes=True)
    if not _allowed(n, min_cell_count):
        return _Withheld(n=True, outcomes=True)
    if not (_allowed(n_outcomes, min_cell_count) and _allowed(n - n_outcomes, min_cell_count)):
        return _Withheld(outcomes=True)
    return _Withheld()


def _withhold_across_labels(
    sizes: Mapping[str, tuple[int | None, int | None]],
    population: tuple[int, int | None],
    min_cell_count: int,
    *,
    withhold_outcomes: bool = False,
) -> dict[str, _Withheld]:
    """Decide what to withhold of each evaluation of one development.

    The population's size is shown (the attrition's last row). The training and test
    rows are parts of the population, and the cross-validated rows are the training rows
    again. Sizes:

    - an evaluation whose number of entries is small is withheld;
    - ``cv`` and ``train`` are withheld together, also when the two differ by a small
      number of entries;
    - the population minus the shown training and test rows must not be small, else the
      smaller of them is withheld too.

    Outcomes are all or nothing (ADR 0011): the split is deterministic and usually
    stratified, so the outcome counts of the training and test rows follow from the
    population's (``floor(test_fraction * E + 0.5)`` test outcomes), and the other way
    round. Every evaluation's outcomes are withheld together when ``withhold_outcomes``
    is set, or when any of these has from 1 to ``min_cell_count - 1`` entries, or entries
    with or without the outcome: the population, an evaluation, the difference of
    ``train`` and ``cv``, or the population minus the training and test rows. Every size
    rule above starts from one of these, so a withheld size always comes with withheld
    outcomes (its metrics would give the size back from the outcome count).

    A missing count (a result collected from an export that withheld it) counts as
    withheld: a missing size withholds that size, and a missing outcome count every
    outcome count.
    """
    n_pop, e_pop = population
    if e_pop is None or any(n is None or e is None for n, e in sizes.values()):
        withhold_outcomes = True
    known = {label: (n or 0, e or 0) for label, (n, e) in sizes.items()}
    n_hidden = {
        label for label, (n, _) in sizes.items() if n is None or not _allowed(n, min_cell_count)
    }
    together = {"train", "cv"} & set(sizes)
    if len(together) == 2 and not _allowed(known["train"][0] - known["cv"][0], min_cell_count):
        n_hidden.add("cv")
    pair = [label for label in ("train", "test") if label in sizes]
    changed = True
    while changed:
        changed = False
        if n_hidden & together and not together <= n_hidden:
            n_hidden |= together
            changed = True
        shown = [label for label in pair if label not in n_hidden]
        if shown and not _allowed(n_pop - sum(known[label][0] for label in shown), min_cell_count):
            n_hidden.add(min(shown, key=lambda label: known[label][0]))
            changed = True
    differences = [(n_pop, e_pop or 0), *known.values()]
    if len(together) == 2:
        (n_t, e_t), (n_c, e_c) = known["train"], known["cv"]
        differences.append((n_t - n_c, e_t - e_c))
    if pair:
        differences.append(
            (
                n_pop - sum(known[label][0] for label in pair),
                (e_pop or 0) - sum(known[label][1] for label in pair),
            )
        )
    outcomes = withhold_outcomes or not all(
        all(_allowed_split(n, e, min_cell_count)) for n, e in differences
    )
    return {label: _Withheld(n=label in n_hidden, outcomes=outcomes) for label in sizes}


@dataclass(frozen=True, slots=True)
class ShareableEvaluation:
    """What may be shown of one evaluation, in an export or a report.

    Every table has the columns of the evaluation's table of the same name, with what may
    not be shown set to missing. `shareable_evaluation` and
    `shareable_development` build it; its docstrings give the rules.

    Attributes:
        label: Which rows were evaluated.
        outcome_type: ``"binary"`` or ``"survival"``.
        n: Entries evaluated, or ``None`` if withheld.
        n_outcomes: Entries with the outcome, or ``None`` if withheld. When it is
            ``None``, every count and every value computed from counts in the tables
            below is missing too.
        confidence_level: Coverage of the confidence intervals.
        bootstrap_samples: Bootstrap samples behind the intervals, if recorded.
        metrics: Like ``Evaluation.metrics``; a suppressed row has no value or interval
            and the reason ``"suppressed"``.
        calibration: Like ``Evaluation.calibration``, with neighbouring groups merged (or,
            for survival, blanked), and ``min_risk`` and ``max_risk`` always missing.
        calibration_curve: Like ``Evaluation.calibration_curve``, without its support
            column ``n``, and blanked where the support is below the minimum.
        thresholds: Like ``Evaluation.thresholds``, with some rows blanked.
        subgroups: Like ``Evaluation.subgroups``, with some sizes blanked.
    """

    label: str
    outcome_type: str
    n: int | None
    n_outcomes: int | None
    confidence_level: float
    bootstrap_samples: int | None
    metrics: pa.Table
    calibration: pa.Table
    calibration_curve: pa.Table
    thresholds: pa.Table
    subgroups: pa.Table
    ci_method: str | None = None
    detail: str = "full"


_SUBGROUP_UNKNOWN: Mapping[str, tuple[int, int]] = {}


def shareable_evaluation(evaluation: Evaluation, *, min_cell_count: int = 5) -> ShareableEvaluation:
    """Return what may be shown of an evaluation on its own (ADR 0011).

    A count is shown only if it is zero or at least ``min_cell_count``, and only if no
    count from 1 to ``min_cell_count - 1`` can be rebuilt from what is shown: by
    subtracting one shown number from another, from a shown total, or by adding groups.
    Table by table:

    - The evaluation's own counts: the number of entries *n*, of outcomes *E* and of
      non-outcomes *n - E* must each be allowed. Otherwise *E* is withheld (and *n* too
      if *n* itself is small), and with it every count and every value computed from
      counts in every table below, since each adds up to *E*: metric values are blanked
      with reason ``"suppressed"``, and so are the calibration groups, the smoothed
      curve, the threshold rows and the subgroup sizes.
    - ``metrics``: see `_shareable_metrics`.
    - ``subgroups``: see `_shareable_subgroups`.
    - ``calibration``: see `_merge_calibration` (binary) and
      `_blank_calibration` (survival).
    - ``thresholds``: see `_shareable_thresholds`.
    - ``calibration_curve``: see `_shareable_curve`.
    - An evaluation labelled ``"recalibrated"`` shows no threshold table and no
      calibration groups, as in `shareable_validation`: with the validation's
      tables they give back the people between two known risks.

    Evaluations that belong to one development are tied to each other and to the
    population; `shareable_development` adds the rules for that. An evaluation
    read back from an export is shown as the export showed it, at the export's minimum
    or a smaller one (`_read_back`).

    Args:
        evaluation: The evaluation.
        min_cell_count: The smallest count that may be shown. ``0`` or ``1`` shows
            everything, unchanged.

    Returns:
        The tables as they may be shown.

    Raises:
        SpecError: If ``min_cell_count`` is negative.
        DataError: If the evaluation was read back from an export written with a
            smaller minimum.

    Example:
        >>> shared = shareable_evaluation(evaluation, min_cell_count=5)  # doctest: +SKIP
        >>> shared.calibration  # doctest: +SKIP
    """
    check_minimum(min_cell_count)
    if _read_back(evaluation._exported_minimum, min_cell_count, "evaluation"):
        return _without_recalibrated_rows(_as_exported(evaluation))
    withheld = _own_counts_withheld(*evaluation._counts(), min_cell_count)
    return _without_recalibrated_rows(_shareable(evaluation, min_cell_count, withheld, rest=None))


def _without_recalibrated_rows(shared: ShareableEvaluation) -> ShareableEvaluation:
    """Leave out the threshold table and calibration groups of a recalibrated evaluation.

    They count the same people as the validation's at cutoffs that the shown
    recalibration maps onto the original scale, so beside the validation's tables
    (another export of the same result) they give back the people between two known
    risks; `shareable_validation` leaves them out for the same reason.
    """
    if shared.label != "recalibrated":
        return shared
    return dataclasses.replace(
        shared,
        thresholds=shared.thresholds.slice(0, 0),
        calibration=shared.calibration.slice(0, 0),
    )


def _read_back(exported: int | None, min_cell_count: int, what: str) -> bool:
    """Return whether a result was read back from an export; refuse a larger minimum.

    A result read back from an export holds tables that the export already suppressed
    at its own minimum. At that minimum or a smaller one they are shown as the export
    showed them. A larger minimum cannot be applied: the counts it would need (the
    blanked cells, the risks at the calibration groups' edges, the support of the
    curve, the data behind the coverage) are not in the export.
    """
    if exported is None:
        return False
    if min_cell_count > exported:
        raise DataError(
            message(
                f"The {what} was read back from an export written with a minimum cell "
                f"count of {exported}, which is below the minimum asked for.",
                "The export suppressed its tables at its own minimum; suppressing them at "
                "a larger one needs counts that are not in the export.",
                f"Ask the site to export with a minimum cell count of {min_cell_count}, or "
                f"give a minimum of {exported} or less to show what the export showed.",
                min_cell_count,
            )
        )
    return True


def _as_exported(evaluation: Evaluation) -> ShareableEvaluation:
    """Return an evaluation read back from an export as the export showed it."""
    curve = evaluation.calibration_curve
    if _CURVE_SUPPORT in curve.column_names:
        curve = curve.drop_columns([_CURVE_SUPPORT])
    n, n_outcomes = evaluation._counts()
    return ShareableEvaluation(
        label=evaluation.label,
        outcome_type=evaluation.outcome_type,
        n=n,
        n_outcomes=n_outcomes,
        confidence_level=evaluation.confidence_level,
        bootstrap_samples=evaluation.bootstrap_samples,
        ci_method=evaluation.ci_method,
        detail=evaluation.detail,
        metrics=evaluation.metrics,
        calibration=_blank_rows(evaluation.calibration, ("min_risk", "max_risk")),
        calibration_curve=curve,
        thresholds=evaluation.thresholds,
        subgroups=evaluation.subgroups,
    )


def _shareable(
    evaluation: Evaluation,
    min_cell_count: int,
    withheld: _Withheld,
    *,
    rest: Mapping[str, tuple[int, int]] | None,
    subgroups: bool = True,
) -> ShareableEvaluation:
    """Apply every rule of one evaluation.

    ``rest`` is as in `_shareable_subgroups`. Without ``subgroups`` (the training
    and cross-validated rows of a development) no subgroup size or subgroup metric is
    shown at all.
    """
    n, n_outcomes = evaluation._counts()
    if min_cell_count <= 1:
        return ShareableEvaluation(
            label=evaluation.label,
            outcome_type=evaluation.outcome_type,
            n=n,
            n_outcomes=n_outcomes,
            confidence_level=evaluation.confidence_level,
            bootstrap_samples=evaluation.bootstrap_samples,
            ci_method=evaluation.ci_method,
            detail=evaluation.detail,
            metrics=evaluation.metrics,
            calibration=evaluation.calibration,
            calibration_curve=_shareable_curve(evaluation.calibration_curve, withheld, 0),
            thresholds=evaluation.thresholds,
            subgroups=evaluation.subgroups,
        )
    suppressed_h = _suppressed_horizons(evaluation, min_cell_count)
    if withheld.outcomes:
        calibration = _blank_rows(evaluation.calibration, _CALIBRATION_HIDDEN)
        merged = calibration
    elif _is_survival(evaluation.calibration):
        calibration = merged = _blank_calibration(
            evaluation.calibration, min_cell_count, suppressed_horizons=suppressed_h
        )
    else:
        merged = _merge_calibration(
            evaluation.calibration, min_cell_count, evaluation.confidence_level
        )
        calibration = merged
    calibration = _blank_rows(calibration, ("min_risk", "max_risk"))
    if subgroups:
        sizes = _shareable_subgroups(
            evaluation.subgroups,
            total=(n or 0, n_outcomes or 0),
            withheld=withheld,
            rest=rest,
            min_cell_count=min_cell_count,
        )
        allowed_sub_h = _allowed_subgroup_horizons(evaluation, sizes, suppressed_h, min_cell_count)
    else:
        sizes = evaluation.subgroups.slice(0, 0)
        allowed_sub_h = set() if evaluation.outcome_type == "survival" else None
    return ShareableEvaluation(
        label=evaluation.label,
        outcome_type=evaluation.outcome_type,
        n=None if withheld.n else n,
        n_outcomes=None if withheld.outcomes else n_outcomes,
        confidence_level=evaluation.confidence_level,
        bootstrap_samples=evaluation.bootstrap_samples,
        ci_method=evaluation.ci_method,
        detail=evaluation.detail,
        metrics=_shareable_metrics(
            evaluation.metrics,
            sizes,
            withheld,
            subgroups=subgroups,
            suppressed_horizons=suppressed_h,
            allowed_subgroup_horizons=allowed_sub_h,
            last_horizon=evaluation._last_horizon(),
        ),
        calibration=calibration,
        calibration_curve=_shareable_curve(
            evaluation.calibration_curve,
            withheld,
            min_cell_count,
            suppressed_horizons=suppressed_h,
        ),
        thresholds=_shareable_thresholds(
            evaluation.thresholds,
            merged,
            withheld,
            min_cell_count,
            suppressed_horizons=suppressed_h,
            horizon_totals=_horizon_totals(evaluation)
            if _is_survival(evaluation.calibration)
            else None,
        ),
        subgroups=sizes,
    )


_CURVE_SUPPORT = "n"
"""The support column of ``Evaluation.calibration_curve``; never shown."""


def _shareable_curve(
    curve: pa.Table,
    withheld: _Withheld,
    min_cell_count: int,
    *,
    suppressed_horizons: frozenset[int] = frozenset(),
) -> pa.Table:
    """Show the smoothed calibration curve only where enough entries support it.

    The curve's support (column ``n``) is the number of entries whose risk lies within
    half a grid step of the grid point. A point is shown only where it is at least
    ``min_cell_count``: where one person's risk stands apart from everyone else's, the
    curve there is close to that person's outcome. The support itself is never shown.
    Every point is blanked with a withheld outcome count, and when the support is not
    recorded (an evaluation built by hand or saved before it was).

    What remains: a point supported by exactly ``min_cell_count`` entries still reflects
    their outcomes through the smoother. It is a smoothed share, not a count.
    """
    support = None
    if _CURVE_SUPPORT in curve.column_names:
        support = curve.column(_CURVE_SUPPORT).to_pylist()
        curve = curve.drop_columns([_CURVE_SUPPORT])
    if min_cell_count <= 1:
        return curve
    if withheld.outcomes or support is None:
        return _blank_rows(curve, _CURVE_HIDDEN)
    horizons = (
        curve.column("horizon").to_pylist()
        if "horizon" in curve.column_names
        else [None] * curve.num_rows
    )
    hide = [
        s is None or s < min_cell_count or (h is not None and int(h) in suppressed_horizons)
        for s, h in zip(support, horizons, strict=True)
    ]
    return _blank_rows(curve, _CURVE_HIDDEN, hide)


_CURVE_HIDDEN = ("observed_risk", "lower", "upper")


def _horizon_totals(evaluation: Evaluation) -> dict[int, tuple[int, int, int]]:
    """Return ``horizon -> (n, events, censored)`` from stored horizon counts or calibration."""
    if evaluation._horizon_counts is not None:
        return {
            int(h): (int(n_h), int(e_h), int(c_h))
            for h, (n_h, e_h, c_h) in evaluation._horizon_counts.items()
        }
    by_horizon: dict[int, list[Row]] = {}
    for row in evaluation.calibration.to_pylist():
        h = row.get("horizon")
        if h is not None:
            by_horizon.setdefault(int(h), []).append(row)
    totals: dict[int, tuple[int, int, int]] = {}
    for h, rows in by_horizon.items():
        if rows and all(
            r.get("n") is not None
            and r.get("n_outcomes") is not None
            and r.get("n_censored") is not None
            for r in rows
        ):
            totals[h] = (
                sum(int(r["n"]) for r in rows),
                sum(int(r["n_outcomes"]) for r in rows),
                sum(int(r["n_censored"]) for r in rows),
            )
    return totals


def _allowed_four_atoms(n: int, e_h: int, c_h: int, e_total: int, min_cell_count: int) -> bool:
    """Return whether every non-empty union of the 4 survival atoms at horizon ``h`` is allowed.

    At horizon ``h``, ``n`` entries partition into four disjoint atoms: events by ``h``
    (``a1 = e_h``), events after ``h`` (``a2 = e_total - e_h``), censored non-outcomes
    before ``h`` (``a3 = c_h``), and uncensored non-outcomes at ``h``
    (``a4 = n - e_total - c_h``). All 14 non-empty proper subsets (7 complementary pairs)
    plus ``n`` must be ``0`` or at least ``min_cell_count``.
    """
    a1 = e_h
    a2 = e_total - e_h
    a3 = c_h
    a4 = (n - e_total) - c_h
    values = (
        n,
        a1,
        n - a1,
        a2,
        n - a2,
        a3,
        n - a3,
        a4,
        n - a4,
        a1 + a2,
        a3 + a4,
        a1 + a3,
        a2 + a4,
        a2 + a3,
        a1 + a4,
    )
    return all(v >= 0 and _allowed(v, min_cell_count) for v in values)


def _suppressed_horizons_from_totals(
    all_horizons: Iterable[int],
    totals: Mapping[int, tuple[int, int, int]],
    e_total: int | None,
    min_cell_count: int,
) -> frozenset[int]:
    """Return survival horizons whose aggregate 4-atom counts or steps are small."""
    horizons_set = {int(h) for h in all_horizons}
    if min_cell_count <= 1 or not horizons_set:
        return frozenset()
    if e_total is None:
        return frozenset(horizons_set)
    candidates: list[int] = []
    for h in sorted(horizons_set):
        if h not in totals:
            continue
        n_h, e_h, c_h = totals[h]
        if _allowed_four_atoms(n_h, e_h, c_h, e_total, min_cell_count):
            candidates.append(h)
    kept: list[int] = []
    for h in reversed(candidates):
        if not kept:
            kept.append(h)
            continue
        n_next, e_next, c_next = totals[kept[-1]]
        n_h, e_h, c_h = totals[h]
        u_next = n_next - e_next - c_next
        u_h = n_h - e_h - c_h
        if (
            _allowed(e_next - e_h, min_cell_count)
            and _allowed(c_next - c_h, min_cell_count)
            and _allowed(u_h - u_next, min_cell_count)
        ):
            kept.append(h)
    return frozenset(horizons_set - set(kept))


def _suppressed_horizons(evaluation: Evaluation, min_cell_count: int) -> frozenset[int]:
    """Return survival horizons whose aggregate counts or cross-horizon steps are small."""
    if evaluation.outcome_type != "survival" or min_cell_count <= 1:
        return frozenset()
    all_horizons: set[int] = set()
    for table in (
        evaluation.metrics,
        evaluation.calibration,
        evaluation.calibration_curve,
        evaluation.thresholds,
    ):
        if "horizon" in table.column_names:
            all_horizons.update(
                int(h) for h in table.column("horizon").to_pylist() if h is not None
            )
    if not all_horizons:
        return frozenset()
    _, e_total = evaluation._counts()
    totals = _horizon_totals(evaluation)
    return _suppressed_horizons_from_totals(all_horizons, totals, e_total, min_cell_count)


def _allowed_subgroup_horizons(
    evaluation: Evaluation,
    sizes: pa.Table,
    suppressed_horizons: frozenset[int],
    min_cell_count: int,
) -> set[tuple[str, int]] | None:
    """Return allowed ``(subgroup, horizon)`` metric pairs for a survival evaluation."""
    if evaluation.outcome_type != "survival" or min_cell_count <= 1:
        return None
    shown = {
        str(row["subgroup"]): (int(row["n"]), int(row["n_outcomes"]))
        for row in sizes.to_pylist()
        if row["n"] is not None and row["n_outcomes"] is not None
    }
    if not shown:
        return set()
    counts = evaluation._subgroup_horizon_counts
    if counts is None:
        return set()
    _, e_total = evaluation._counts()
    totals = _horizon_totals(evaluation)
    visible_horizons = sorted(h for h in totals if h not in suppressed_horizons)
    allowed: set[tuple[str, int]] = set()
    for s, (_, e_s_total) in shown.items():
        cand_s: list[int] = []
        for h in visible_horizons:
            pair = counts.get((s, h))
            if pair is None:
                continue
            n_s, e_s, c_s = pair
            if _allowed_four_atoms(n_s, e_s, c_s, e_s_total, min_cell_count):
                cand_s.append(h)
        kept_s: list[int] = []
        for h in reversed(cand_s):
            if not kept_s:
                kept_s.append(h)
                continue
            n_next, e_next, c_next = counts[(s, kept_s[-1])]
            n_s, e_s, c_s = counts[(s, h)]
            u_next = n_next - e_next - c_next
            u_s = n_s - e_s - c_s
            if (
                _allowed(e_next - e_s, min_cell_count)
                and _allowed(c_next - c_s, min_cell_count)
                and _allowed(u_s - u_next, min_cell_count)
            ):
                kept_s.append(h)
        for h in kept_s:
            allowed.add((s, h))

    by_variable: dict[str, list[str]] = {}
    for s in shown:
        by_variable.setdefault(_variable(s), []).append(s)

    changed = True
    while changed:
        changed = False
        for h in visible_horizons:
            n_h, e_h, c_h = totals[h]
            u_h = n_h - e_h - c_h
            for levels_in_var in by_variable.values():
                while True:
                    active = [s for s in levels_in_var if (s, h) in allowed]
                    if not active:
                        break
                    sum_n = sum(counts[(s, h)][0] for s in active)
                    sum_e = sum(counts[(s, h)][1] for s in active)
                    sum_c = sum(counts[(s, h)][2] for s in active)
                    sum_u = sum_n - sum_e - sum_c
                    if e_total is not None:
                        rem_e_tot = e_total - sum(shown[s][1] for s in active)
                        ok = _allowed_four_atoms(
                            n_h - sum_n, e_h - sum_e, c_h - sum_c, rem_e_tot, min_cell_count
                        )
                    else:
                        ok = all(
                            _allowed(v, min_cell_count)
                            for v in (e_h - sum_e, c_h - sum_c, u_h - sum_u, n_h - sum_n)
                        )
                    if ok:
                        break
                    worst = min(active, key=lambda s: (counts[(s, h)][1], counts[(s, h)][0]))
                    allowed.remove((worst, h))
                    changed = True
        for levels_in_var in by_variable.values():
            for idx, h1 in enumerate(visible_horizons):
                n1, e1, c1 = totals[h1]
                for h2 in visible_horizons[idx + 1 :]:
                    n2, e2, c2 = totals[h2]
                    while True:
                        common = [
                            s for s in levels_in_var if (s, h1) in allowed and (s, h2) in allowed
                        ]
                        if not common:
                            break
                        rn1 = n1 - sum(counts[(s, h1)][0] for s in common)
                        re1 = e1 - sum(counts[(s, h1)][1] for s in common)
                        rc1 = c1 - sum(counts[(s, h1)][2] for s in common)
                        ru1 = rn1 - re1 - rc1
                        rn2 = n2 - sum(counts[(s, h2)][0] for s in common)
                        re2 = e2 - sum(counts[(s, h2)][1] for s in common)
                        rc2 = c2 - sum(counts[(s, h2)][2] for s in common)
                        ru2 = rn2 - re2 - rc2
                        if rn1 == 0 and rn2 == 0:
                            break
                        if (
                            _allowed(re2 - re1, min_cell_count)
                            and _allowed(rc2 - rc1, min_cell_count)
                            and _allowed(ru1 - ru2, min_cell_count)
                        ):
                            break
                        worst = min(common, key=lambda s: (counts[(s, h1)][1], counts[(s, h1)][0]))
                        allowed.remove((worst, h1))
                        changed = True
        if changed:
            for s in shown:
                rem = sorted(h for sub, h in allowed if sub == s)
                if len(rem) <= 1:
                    continue
                kept_s = []
                for h in reversed(rem):
                    if not kept_s:
                        kept_s.append(h)
                        continue
                    n_next, e_next, c_next = counts[(s, kept_s[-1])]
                    n_s, e_s, c_s = counts[(s, h)]
                    u_next = n_next - e_next - c_next
                    u_s = n_s - e_s - c_s
                    if (
                        _allowed(e_next - e_s, min_cell_count)
                        and _allowed(c_next - c_s, min_cell_count)
                        and _allowed(u_s - u_next, min_cell_count)
                    ):
                        kept_s.append(h)
                    else:
                        allowed.remove((s, h))
    return allowed


def _shareable_metrics(
    metrics: pa.Table,
    sizes: pa.Table,
    withheld: _Withheld,
    *,
    subgroups: bool = True,
    suppressed_horizons: frozenset[int] = frozenset(),
    allowed_subgroup_horizons: set[tuple[str, int]] | None = None,
    last_horizon: int | None = None,
) -> pa.Table:
    """Blank the metric rows that describe too few people.

    Every row is blanked, with reason ``"suppressed"``, when the evaluation's outcome
    count is withheld. A subgroup's metrics are shown only where its size is shown
    (``sizes``, the subgroup sizes as they may be shown): the metrics give the size back.
    Calibration-in-the-large with the observed / expected ratio gives the subgroup's
    outcome rate exactly (``rate = O/E * CITL / (O/E - 1)``), and so does the Brier score
    with the scaled Brier score, and a rate with a denominator up to the evaluation's
    size has few candidates. Without ``subgroups`` the subgroup rows are left out.
    """
    import pyarrow as pa

    shown = {
        row["subgroup"]
        for row in sizes.to_pylist()
        if row["n"] is not None and row["n_outcomes"] is not None
    }
    rows = []
    for row in metrics.to_pylist():
        subgroup = row["subgroup"]
        if subgroup is not None and not subgroups:
            continue
        row_horizon = row.get("horizon")
        hide_horizon = (row_horizon is not None and int(row_horizon) in suppressed_horizons) or (
            row_horizon is None and last_horizon is not None and last_horizon in suppressed_horizons
        )
        hide_sub_horizon = False
        if subgroup is not None and allowed_subgroup_horizons is not None:
            check_h = last_horizon if row_horizon is None else int(row_horizon)
            if check_h is not None and (subgroup, check_h) not in allowed_subgroup_horizons:
                hide_sub_horizon = True
        if (
            withheld.outcomes
            or hide_horizon
            or hide_sub_horizon
            or (subgroup is not None and subgroup not in shown)
        ):
            row.update(value=None, lower=None, upper=None, reason=_SUPPRESSED)
        rows.append(row)
    return pa.Table.from_pylist(rows, schema=metrics.schema)


def _shareable_subgroups(
    subgroups: pa.Table,
    *,
    total: tuple[int, int],
    withheld: _Withheld,
    rest: Mapping[str, tuple[int, int]] | None,
    min_cell_count: int,
) -> pa.Table:
    """Blank the subgroup sizes that show, or let one rebuild, a small count.

    A subgroup's ``n`` and ``n_outcomes`` are blanked together when:

    - the evaluation's outcome count is withheld;
    - its entries, outcomes or non-outcomes are small;
    - ``rest`` is given, and the rest of the population in that subgroup (``rest``, by
      subgroup; zero if absent) has small entries, outcomes or non-outcomes: the
      population's size by sex or age group is shown by the covariate summary, so the
      population's level minus this level would give the rest back. ``rest`` is the
      empty ``_SUBGROUP_UNKNOWN`` when the rest is not known, and every size is blanked.

    A subgroup's metrics are shown only where its size is (`_shareable_metrics`).

    The levels of one variable (``sex=female``, ``sex=male``) add up to at most the
    evaluation's *n*, *E* and *n - E*, which are shown. Then, as in `suppress_levels`
    with those totals, while the total minus the shown levels of a variable is small in
    entries, outcomes or non-outcomes, the shown level with the fewest is blanked too.
    """
    import pyarrow as pa

    hidden_columns = ("n", "n_outcomes")
    if withheld.outcomes or rest is _SUBGROUP_UNKNOWN:
        return _blank_rows(subgroups, hidden_columns)
    rows = subgroups.to_pylist()
    small = [
        row["n"] is None
        or row["n_outcomes"] is None
        or not all(_allowed_split(row["n"], row["n_outcomes"], min_cell_count))
        or (
            rest is not None
            and not all(_allowed_split(*rest.get(row["subgroup"], (0, 0)), min_cell_count))
        )
        for row in rows
    ]
    n, e = total
    extended = subgroups.append_column(
        "n_without",
        pa.array(
            [
                None
                if row["n"] is None or row["n_outcomes"] is None
                else row["n"] - row["n_outcomes"]
                for row in rows
            ],
            pa.int64(),
        ),
    )
    extended = _blank_rows(extended, (*hidden_columns, "n_without"), small)
    shown = suppress_levels(
        extended,
        group=[_variable(row["subgroup"]) for row in rows],
        counts=(*hidden_columns, "n_without"),
        totals={"n": n, "n_outcomes": e, "n_without": n - e},
        min_cell_count=min_cell_count,
    )
    return shown.drop_columns(["n_without"])


_CALIBRATION_HIDDEN = (
    "n",
    "n_outcomes",
    "n_censored",
    "mean_risk",
    "observed_risk",
    "lower",
    "upper",
)


def _is_survival(calibration: pa.Table) -> bool:
    return any(h is not None for h in calibration.column("horizon").to_pylist())


def _merge_calibration(
    calibration: pa.Table, min_cell_count: int, confidence_level: float
) -> pa.Table:
    """Merge neighbouring risk groups until none shows a small count (binary outcomes).

    Groups are merged from the lowest risk up: a group is closed once its entries with
    and without the outcome are each zero or at least the minimum, and a last group that
    is not is merged into the groups below it. The merged groups are numbered again from
    1, with their mean risk, observed risk and Wilson interval recomputed; when no
    group is merged every group keeps its own values, so that merging merged groups
    again changes nothing. ``min_risk`` and ``max_risk`` are kept here for
    `_shareable_thresholds` and blanked before anything is shown (each is one
    person's risk).

    Nothing is blanked, so every group is shown and no group can be rebuilt from the
    total: blanking a small group and then, because the blanked groups add up to the
    total minus the shown ones, its neighbours, can empty the whole table. Since the
    evaluation's own *E* and *n - E* are allowed (else the table is blanked), merging
    always ends with groups that are each allowed.
    """
    import numpy as np
    import pyarrow as pa

    from prognos._metrics import wilson_interval

    if calibration.num_rows == 0:
        return calibration

    def allowed(group: list[Row]) -> bool:
        events = sum(r["n_outcomes"] for r in group)
        others = sum(r["n"] for r in group) - events
        return _allowed(events, min_cell_count) and _allowed(others, min_cell_count)

    merged: list[list[Row]] = []
    current: list[Row] = []
    for row in sorted(calibration.to_pylist(), key=lambda r: r["risk_group"]):
        current.append(row)
        if allowed(current):
            merged.append(current)
            current = []
    while current and not allowed(current) and merged:
        current = merged.pop() + current
    if current:
        merged.append(current)
    schema = pa.schema([field.with_nullable(True) for field in calibration.schema])
    if all(len(group) == 1 for group in merged):
        kept = [dict(group[0], risk_group=k) for k, group in enumerate(merged, start=1)]
        return pa.Table.from_pylist(kept, schema)

    def extreme(values: list[Any], pick: Callable[[list[Any]], Any]) -> Any:  # noqa: ANN401
        known = [v for v in values if v is not None]
        return pick(known) if len(known) == len(values) else None

    n = np.array([sum(r["n"] for r in g) for g in merged], dtype=np.float64)
    events = np.array([sum(r["n_outcomes"] for r in g) for g in merged], dtype=np.float64)
    lower, upper = wilson_interval(events, n, confidence_level)
    columns = {
        "horizon": pa.nulls(len(merged), pa.int64()),
        "risk_group": pa.array(range(1, len(merged) + 1), pa.int64()),
        "min_risk": pa.array(
            [extreme([r["min_risk"] for r in g], min) for g in merged], pa.float64()
        ),
        "max_risk": pa.array(
            [extreme([r["max_risk"] for r in g], max) for g in merged], pa.float64()
        ),
        "n": pa.array(n.astype(np.int64), pa.int64()),
        "n_outcomes": pa.array(events.astype(np.int64), pa.int64()),
        "n_censored": pa.nulls(len(merged), pa.int64()),
        "mean_risk": pa.array(
            [sum(r["mean_risk"] * r["n"] for r in g) / sum(r["n"] for r in g) for g in merged],
            pa.float64(),
        ),
        "observed_risk": pa.array(events / n, pa.float64()),
        "lower": pa.array(lower, pa.float64()),
        "upper": pa.array(upper, pa.float64()),
    }
    return pa.table({name: columns[name] for name in calibration.column_names}).cast(schema)


def _by_horizon(rows: list[Row]) -> list[list[Row]]:
    groups: dict[Any, list[Row]] = {}
    for row in rows:
        groups.setdefault(row.get("horizon"), []).append(row)
    return list(groups.values())


def _blank_calibration(
    calibration: pa.Table,
    min_cell_count: int,
    *,
    suppressed_horizons: frozenset[int] = frozenset(),
) -> pa.Table:
    """Blank calibration groups that show, or let one rebuild, a small count (survival).

    Survival groups cannot be merged: their observed risk is a Kaplan-Meier estimate,
    which the table does not hold enough to recompute. A group is blanked when its
    entries, outcomes, censored entries, uncensored controls, or cross-horizon differences
    are small. The groups of one horizon add up to that horizon's totals, so the blanked
    groups together must not reveal a small count or cross-horizon difference either.
    """
    import pyarrow as pa

    def row_parts(row: Row) -> tuple[int, int, int, int, int, int, int]:
        n, e = int(row["n"]), int(row["n_outcomes"])
        c = int(row["n_censored"])
        u = n - e - c
        return n, e, c, u, n - e, n - c, e + c

    rows = calibration.to_pylist()
    grouped: dict[int | None, list[Row]] = {}
    for row in rows:
        raw_h = row.get("horizon")
        key = None if raw_h is None else int(raw_h)
        grouped.setdefault(key, []).append(row)

    raw_by_h: dict[int | None, dict[int, tuple[int, int, int]]] = {}
    missing_h: set[int | None] = set()
    for h, group in grouped.items():
        if any(
            r.get("n") is None or r.get("n_outcomes") is None or r.get("n_censored") is None
            for r in group
        ):
            missing_h.add(h)
            continue
        raw_by_h[h] = {
            int(r["risk_group"]): (
                int(r["n"]),
                int(r["n_outcomes"]),
                int(r["n_censored"]),
            )
            for r in group
        }

    def diff_allowed(ids: set[int], cur_h: int, later_h: int) -> bool:
        raw_cur = raw_by_h.get(cur_h)
        raw_later = raw_by_h.get(later_h)
        if raw_cur is None or raw_later is None:
            return True
        if not all(rg in raw_cur and rg in raw_later for rg in ids):
            return True
        n_diff = sum(raw_later[rg][0] - raw_cur[rg][0] for rg in ids)
        e_diff = sum(raw_later[rg][1] - raw_cur[rg][1] for rg in ids)
        c_diff = sum(raw_later[rg][2] - raw_cur[rg][2] for rg in ids)
        u_diff = sum(
            (raw_cur[rg][0] - raw_cur[rg][1] - raw_cur[rg][2])
            - (raw_later[rg][0] - raw_later[rg][1] - raw_later[rg][2])
            for rg in ids
        )
        return (
            _allowed(n_diff, min_cell_count)
            and _allowed(e_diff, min_cell_count)
            and _allowed(c_diff, min_cell_count)
            and _allowed(u_diff, min_cell_count)
        )

    visible_later: dict[int, list[int]] = {}
    kept_horizons: list[int] = []
    hidden_groups_by_h: dict[int | None, set[int]] = {}

    for h in sorted(grouped, key=lambda v: (v is not None, v or 0), reverse=True):
        group = grouped[h]
        if (h is not None and h in suppressed_horizons) or h in missing_h:
            for row in group:
                _blank(row, _CALIBRATION_HIDDEN)
            hidden_groups_by_h[h] = {int(r["risk_group"]) for r in group}
            continue
        hidden: list[Row] = []
        hidden_ids: set[int] = set()
        for row in group:
            rg = int(row["risk_group"])
            bad = any(not _allowed(v, min_cell_count) for v in row_parts(row))
            if not bad and h is not None:
                n, e, c = raw_by_h[h][rg]
                u = n - e - c
                later = [hn for hn in visible_later.get(rg, []) if hn > h]
                for h_next in later:
                    n_next, e_next, c_next = raw_by_h[h_next][rg]
                    u_next = n_next - e_next - c_next
                    if not (
                        _allowed(n_next - n, min_cell_count)
                        and _allowed(e_next - e, min_cell_count)
                        and _allowed(c_next - c, min_cell_count)
                        and _allowed(u - u_next, min_cell_count)
                    ):
                        bad = True
                        break
            if bad:
                hidden.append(row)
                hidden_ids.add(rg)
        while True:
            visible = [row for row in group if int(row["risk_group"]) not in hidden_ids]
            if not visible:
                break
            sums = [sum(row_parts(row)[k] for row in hidden) for k in range(7)]
            within_ok = True if not hidden else all(_allowed(v, min_cell_count) for v in sums)
            across_ok = True
            pick_from: set[int] | None = None
            if within_ok and h is not None and kept_horizons:
                for later_h in kept_horizons:
                    later_hidden = hidden_groups_by_h[later_h]
                    if (
                        hidden_ids
                        and hidden_ids.isdisjoint(later_hidden)
                        and not diff_allowed(hidden_ids, h, later_h)
                    ):
                        across_ok = False
                        pick_from = None
                        break
                    if (
                        later_hidden
                        and later_hidden.isdisjoint(hidden_ids)
                        and not diff_allowed(later_hidden, h, later_h)
                    ):
                        across_ok = False
                        pick_from = later_hidden
                        break
                    union_ids = hidden_ids | later_hidden
                    if (
                        union_ids
                        and len(union_ids) < len(group)
                        and not diff_allowed(union_ids, h, later_h)
                    ):
                        across_ok = False
                        pick_from = None
                        break
            if within_ok and across_ok:
                break
            pool = visible
            if pick_from is not None:
                preferred = [row for row in visible if int(row["risk_group"]) in pick_from]
                if preferred:
                    pool = preferred
            picked = min(pool, key=lambda row: row_parts(row)[0])
            hidden.append(picked)
            hidden_ids.add(int(picked["risk_group"]))
        for row in hidden:
            _blank(row, _CALIBRATION_HIDDEN)
        hidden_groups_by_h[h] = hidden_ids
        if h is not None and len(hidden_ids) < len(group):
            kept_horizons.append(h)
            for row in group:
                rg = int(row["risk_group"])
                if rg not in hidden_ids:
                    visible_later.setdefault(rg, []).append(h)
    schema = pa.schema([field.with_nullable(True) for field in calibration.schema])
    return pa.Table.from_pylist(rows, schema)


_THRESHOLD_COUNTS = ("true_positives", "false_positives", "true_negatives", "false_negatives")


_THRESHOLD_HIDDEN = (
    *_THRESHOLD_COUNTS,
    "sensitivity",
    "specificity",
    "positive_predictive_value",
    "negative_predictive_value",
    "net_benefit",
)


def _group_cutoffs(groups: list[Row]) -> list[tuple[float, int, int]]:
    """Return (cutoff, outcomes flagged, others flagged) at each group's lowest risk.

    The entries flagged at a group's lowest risk are that group and the groups above it,
    so the calibration table gives the counts there, though not where it is. Only groups
    whose counts and lowest risk are all known count.
    """
    ordered = sorted(groups, key=lambda row: row["risk_group"])
    if any(r["n"] is None or r["n_outcomes"] is None or r["min_risk"] is None for r in ordered):
        return []
    cutoffs = []
    for k, row in enumerate(ordered):
        above = ordered[k:]
        events = sum(int(r["n_outcomes"]) for r in above)
        others = sum(int(r["n"]) for r in above) - events
        cutoffs.append((float(row["min_risk"]), events, others))
    return cutoffs


def _survival_group_cutoffs(
    groups: list[Row], *, horizon_total: tuple[int, int, int] | None = None
) -> list[tuple[float, int, int]]:
    """Return cumulative cutoffs for a zero-censoring survival horizon.

    Includes every contiguous suffix of shown groups (plus contiguous prefixes against the
    horizon total when ``horizon_total`` is given), so blanking some groups does not disable
    gap checks for the remaining groups.
    """
    ordered = sorted(groups, key=lambda row: row["risk_group"])
    if not ordered:
        return []
    if horizon_total is not None:
        if horizon_total[2] != 0:
            return []
    elif any(r.get("n_censored") is None or int(r["n_censored"]) != 0 for r in ordered):
        return []
    cutoffs: list[tuple[float, int, int]] = []
    events, others = 0, 0
    for row in reversed(ordered):
        if row["n"] is None or row["n_outcomes"] is None or row["min_risk"] is None:
            break
        e_g = int(row["n_outcomes"])
        n_g = int(row["n"])
        events += e_g
        others += n_g - e_g
        cutoffs.append((float(row["min_risk"]), events, others))
    if horizon_total is not None:
        ev_h = horizon_total[1]
        ctrl_h = horizon_total[0] - ev_h
        pre_e, pre_o = 0, 0
        for k in range(len(ordered) - 1):
            row = ordered[k]
            if row["n"] is None or row["n_outcomes"] is None:
                break
            e_g = int(row["n_outcomes"])
            n_g = int(row["n"])
            pre_e += e_g
            pre_o += n_g - e_g
            next_row = ordered[k + 1]
            cut = next_row["min_risk"] if next_row["min_risk"] is not None else row["max_risk"]
            if cut is not None:
                cutoffs.append((float(cut), ev_h - pre_e, ctrl_h - pre_o))
    return list(dict.fromkeys(cutoffs))


def _shareable_thresholds(
    thresholds: pa.Table,
    calibration: pa.Table,
    withheld: _Withheld,
    min_cell_count: int,
    *,
    suppressed_horizons: frozenset[int] = frozenset(),
    horizon_totals: Mapping[int, tuple[int, int, int]] | None = None,
) -> pa.Table:
    """Blank threshold rows that show, or let one rebuild, a small count.

    The counts are cumulative: going up the grid, true and false positives only fall.
    Besides the threshold rows, a reader knows the counts flagged at two other kinds of
    cutoff: everyone (*E* and *n - E*, from the first row) and nobody (zero), and the
    lowest risk of each calibration group as shown (binary outcomes, or survival horizons
    with zero censoring before the horizon). Cross-horizon totals and pairs on survival
    thresholds are checked backwards from the last horizon so no exact or same-direction
    difference across horizons (at the same or different thresholds) is small. A blanked
    row has every count and every ratio blanked, net benefit included.

    Every row is blanked when the evaluation's outcome count is withheld.
    """
    import pyarrow as pa

    if withheld.outcomes:
        return _blank_rows(thresholds, _THRESHOLD_HIDDEN)
    groups_by_horizon: dict[Any, list[Row]] = {}
    for row in calibration.to_pylist():
        groups_by_horizon.setdefault(row["horizon"], []).append(row)
    rows = thresholds.to_pylist()
    lines_by_horizon: dict[Any, list[Row]] = {}
    for row in rows:
        lines_by_horizon.setdefault(row.get("horizon"), []).append(row)

    shown_horizons: list[tuple[int, int, dict[float, tuple[int, int, int, int]]]] = []
    for horizon in sorted(lines_by_horizon, key=lambda v: (v is not None, v or 0), reverse=True):
        ordered = sorted(lines_by_horizon[horizon], key=lambda row: row["threshold"])
        if not ordered:
            continue
        if horizon is not None and int(horizon) in suppressed_horizons:
            for row in ordered:
                _blank(row, _THRESHOLD_HIDDEN)
            continue
        whole = next(
            (r for r in ordered if all(r[name] is not None for name in _THRESHOLD_COUNTS)),
            None,
        )
        if whole is None:
            for row in ordered:
                _blank(row, _THRESHOLD_HIDDEN)
            continue
        everyone = (
            -math.inf,
            int(whole["true_positives"]) + int(whole["false_negatives"]),
            int(whole["false_positives"]) + int(whole["true_negatives"]),
        )
        ev_h, ctrl_h = everyone[1], everyone[2]
        if horizon is not None:
            if not _allowed(ev_h, min_cell_count) or not _allowed(ctrl_h, min_cell_count):
                for row in ordered:
                    _blank(row, _THRESHOLD_HIDDEN)
                continue
            if any(
                not _allowed(ev_next - ev_h, min_cell_count)
                or not _allowed(ctrl_h - ctrl_next, min_cell_count)
                for ev_next, ctrl_next, _ in shown_horizons
            ):
                for row in ordered:
                    _blank(row, _THRESHOLD_HIDDEN)
                continue
            h_tot = None if horizon_totals is None else horizon_totals.get(int(horizon))
            groups = _survival_group_cutoffs(
                groups_by_horizon.get(horizon, []), horizon_total=h_tot
            )
        else:
            groups = _group_cutoffs(groups_by_horizon.get(horizon, []))
        fixed = sorted([everyone, *groups, (math.inf, 0, 0)], key=lambda item: item[0])

        def allowed(a: tuple[float, int, int], b: tuple[float, int, int]) -> bool:
            return _allowed(a[1] - b[1], min_cell_count) and _allowed(a[2] - b[2], min_cell_count)

        previous = fixed[0]
        kept_rows: dict[float, tuple[int, int, int, int]] = {}
        for row in ordered:
            counts = [row[name] for name in _THRESHOLD_COUNTS]
            if any(c is None for c in counts):
                _blank(row, _THRESHOLD_HIDDEN)
                continue
            t = float(row["threshold"])
            tp = int(row["true_positives"])
            fp = int(row["false_positives"])
            tn = int(row["true_negatives"])
            fn = int(row["false_negatives"])
            here = (t, tp, fp)
            below = [c for c in fixed if c[0] <= here[0]]
            if below and below[-1][0] > previous[0]:
                previous = below[-1]
            above = next(c for c in fixed if c[0] > here[0])
            cross_ok = True
            if horizon is not None:
                for _, _, later_rows in shown_horizons:
                    for t_later, (tp_next, fp_next, tn_next, fn_next) in later_rows.items():
                        if not _allowed((tp_next + fp_next) - (tp + fp), min_cell_count):
                            cross_ok = False
                            break
                        de, do = tp_next - tp, fp_next - fp
                        if t_later == t:
                            if not (
                                _allowed(de, min_cell_count)
                                and _allowed(do, min_cell_count)
                                and _allowed(tn - tn_next, min_cell_count)
                                and _allowed(fn - fn_next, min_cell_count)
                            ):
                                cross_ok = False
                                break
                        else:
                            if de * do >= 0 and not (
                                _allowed(de, min_cell_count) and _allowed(do, min_cell_count)
                            ):
                                cross_ok = False
                                break
                            dtn, dfn = tn - tn_next, fn - fn_next
                            if dtn * dfn >= 0 and not (
                                _allowed(dtn, min_cell_count) and _allowed(dfn, min_cell_count)
                            ):
                                cross_ok = False
                                break
                    if not cross_ok:
                        break
            if cross_ok and allowed(previous, here) and allowed(here, above):
                previous = here
                kept_rows[t] = (tp, fp, tn, fn)
            else:
                _blank(row, _THRESHOLD_HIDDEN)
        if horizon is not None and kept_rows:
            shown_horizons.append((ev_h, ctrl_h, kept_rows))
    schema = pa.schema([field.with_nullable(True) for field in thresholds.schema])
    return pa.Table.from_pylist(rows, schema)


@dataclass(frozen=True, slots=True)
class ShareableDevelopment:
    """What may be shown of a development result, in an export or a report.

    Built by `shareable_development`, whose docstring gives the rules.

    Attributes:
        n: Entries in the development population; always shown (the attrition's last
            row).
        n_outcomes: Entries with the outcome, or ``None`` if withheld. When it is
            ``None``, everything that depends on outcomes is withheld.
        evaluations: What may be shown of each evaluation, by label.
        attrition: Like ``Attrition.to_arrow``, through `suppress_attrition`.
        covariate_summary: Like ``DevelopmentSummary.covariate_summary``, through
            `suppress_covariate_summary`.
        diagnostics: One row per check: ``check_id``, ``status``, ``value``,
            ``message``.
        tuning: Like ``Model.tuning``, or ``None`` without tuning.
    """

    n: int
    n_outcomes: int | None
    evaluations: Mapping[str, ShareableEvaluation]
    attrition: pa.Table
    covariate_summary: pa.Table
    diagnostics: pa.Table
    tuning: pa.Table | None


def shareable_development(
    result: DevelopmentResult, *, min_cell_count: int = 5
) -> ShareableDevelopment:
    """Return what may be shown of a development result (ADR 0011).

    Each evaluation follows the rules of `shareable_evaluation`. Across tables:

    - Outcome counts are all or nothing. The split is deterministic and usually
      stratified, so the outcome counts of the training and test rows follow from the
      population's (``floor(test_fraction * E + 0.5)`` test outcomes) and the other way
      round. If the population or any evaluation has from 1 to ``min_cell_count - 1``
      entries with or without the outcome, or another rule of
      `_withhold_across_labels` or `model_outcomes_withheld` applies,
      everything that depends on outcomes is withheld together: the population's
      outcome count (here, in the attrition, and in the covariate summary's columns by
      outcome), every evaluation with all its tables, the tuning scores, and the
      diagnostics that quote outcome counts. The model directory of an export leaves
      out its test performance and tuning scores too. Entries, people and the
      covariate counts stay.
    - The population's size is always shown (the attrition's last row).
    - ``attrition`` is `suppress_attrition`, the same table as in a saved model.
    - ``covariate_summary`` is `suppress_covariate_summary`, the same table as in a
      saved model.
    - The evaluations' sizes: an evaluation's size is withheld when it is small, when it
      differs from another by a small count, or when the population minus the shown
      evaluations is small (see `_withhold_across_labels`).
    - Subgroups are shown for the test rows only: the training and cross-validated rows
      show neither subgroup sizes nor subgroup metrics. The training, cross-validated
      and test rows of a subgroup add up to the population's level of the same
      variable, which the covariate summary shows, partly, in finer age groups; showing
      two of them would let a reader take the population's level and subtract the
      covariate summary's shown age groups from it. The test sizes are shown when the
      training rows cover the rest of the population and record their own subgroup
      sizes, and then each level is checked against the rest of the population in it
      (see `_shareable_subgroups`). A test subgroup's metrics are shown only where
      its size is.
    - The test subgroup sizes by sex and age band and the covariate summary's levels of
      sex and age group count the same people (the test rows, beside the training rows,
      and the population): `suppress_across_tables` blanks what the two give back
      together. The model directory of an export carries this covariate summary.
    - ``diagnostics``: see `_diagnostic_rows`.
    - ``tuning``: the scores are computed from the training outcomes, so they are blanked
      when the outcome counts are withheld.

    A result read back from an export is shown as the export showed it, at the export's
    minimum or a smaller one (see `_read_back`).

    Args:
        result: The development result.
        min_cell_count: The smallest count that may be shown. ``0`` or ``1`` shows
            everything, unchanged.

    Returns:
        The tables as they may be shown.

    Raises:
        SpecError: If ``min_cell_count`` is negative.
        DataError: If the result was read back from an export written with a smaller
            minimum.

    Example:
        >>> shared = shareable_development(result, min_cell_count=5)  # doctest: +SKIP
        >>> shared.evaluations["test"].n_outcomes  # doctest: +SKIP
    """
    import pyarrow as pa

    check_minimum(min_cell_count)
    model = result.model
    development = model.development
    evaluations: dict[str, Evaluation] = {str(k): v for k, v in result.evaluation.items()}
    if _read_back(result._exported_minimum, min_cell_count, "development result"):
        return ShareableDevelopment(
            n=development.n,
            n_outcomes=development.n_outcomes,
            evaluations={label: _as_exported(e) for label, e in evaluations.items()},
            attrition=development.attrition.to_arrow(),
            covariate_summary=development.covariate_summary,
            diagnostics=_diagnostics_as_exported(result.diagnostics.to_arrow().to_pylist()),
            tuning=model.tuning,
        )
    withheld, outcomes_withheld = _development_withheld(result, min_cell_count)
    rest = _rest_of_population(evaluations, development.n)
    shared = {
        label: _shareable(
            evaluation,
            min_cell_count,
            withheld[label],
            rest=rest if label == "test" else _SUBGROUP_UNKNOWN,
            subgroups=label == "test",
        )
        for label, evaluation in evaluations.items()
    }
    summary = suppress_covariate_summary(
        development.covariate_summary,
        n=development.n,
        n_outcomes=development.n_outcomes,
        min_cell_count=min_cell_count,
        withhold_outcomes=outcomes_withheld,
    )
    test = shared.get("test")
    population = (development.n, None if outcomes_withheld else development.n_outcomes)
    if min_cell_count <= 1:
        pass
    elif test is None:
        summary, _ = suppress_across_tables(
            summary,
            _subgroup_sizes([]),
            population=population,
            part=(None, None),
            dependents=_SUMMARY_DEPENDENTS,
            min_cell_count=min_cell_count,
        )
    else:
        eval_test = evaluations["test"]
        sup_h = _suppressed_horizons(eval_test, min_cell_count)
        train = evaluations.get("train")
        summary, sizes = suppress_across_tables(
            summary,
            test.subgroups,
            population=population,
            part=eval_test._counts(),
            rest=None if rest is _SUBGROUP_UNKNOWN else rest,
            rest_total=None if train is None else train._counts(),
            dependents=_SUMMARY_DEPENDENTS,
            min_cell_count=min_cell_count,
        )
        allowed_sub_h = _allowed_subgroup_horizons(eval_test, sizes, sup_h, min_cell_count)
        shared["test"] = dataclasses.replace(
            test,
            subgroups=sizes,
            metrics=_shareable_metrics(
                eval_test.metrics,
                sizes,
                withheld["test"],
                suppressed_horizons=sup_h,
                allowed_subgroup_horizons=allowed_sub_h,
                last_horizon=eval_test._last_horizon(),
            ),
        )
    attrition = suppress_attrition(
        development.attrition.to_arrow(),
        min_cell_count=min_cell_count,
        withhold_outcomes=outcomes_withheld,
    )
    diagnostics = _diagnostic_rows(
        result.diagnostics.to_arrow().to_pylist(),
        attrition=attrition.to_pylist(),
        outcomes_withheld=outcomes_withheld,
        min_cell_count=min_cell_count,
    )
    tuning = model.tuning
    if tuning is not None and outcomes_withheld:
        tuning = _blank_rows(tuning, ("score",))
    return ShareableDevelopment(
        n=development.n,
        n_outcomes=None if outcomes_withheld else development.n_outcomes,
        evaluations=shared,
        attrition=attrition,
        covariate_summary=summary,
        diagnostics=pa.Table.from_pylist(diagnostics, schema=pa.schema(_diagnostic_fields())),
        tuning=tuning,
    )


def _development_withheld(
    result: DevelopmentResult, min_cell_count: int
) -> tuple[dict[str, _Withheld], bool]:
    """Return what is withheld of each evaluation, and whether the outcome counts are."""
    development = result.model.development
    sizes = {str(label): e._counts() for label, e in result.evaluation.items()}
    if min_cell_count <= 1:
        return {label: _Withheld() for label in sizes}, False
    by_model = model_outcomes_withheld(development, min_cell_count=min_cell_count)
    withheld = _withhold_across_labels(
        sizes,
        (development.n, development.n_outcomes),
        min_cell_count,
        withhold_outcomes=by_model,
    )
    return withheld, by_model or any(w.outcomes for w in withheld.values())


def development_withheld(
    result: DevelopmentResult, *, min_cell_count: int
) -> tuple[frozenset[str], bool]:
    """Return the labels whose sizes are withheld, and whether the outcome counts are.

    The rules are those of `shareable_development`, without building its tables;
    for printed summaries.

    Args:
        result: The development result.
        min_cell_count: The smallest count that may be shown.

    Returns:
        The labels of the evaluations whose number of entries is withheld, and whether
        everything that depends on outcomes is withheld.
    """
    withheld, outcomes = _development_withheld(result, min_cell_count)
    return frozenset(label for label, w in withheld.items() if w.n), outcomes


def _diagnostic_fields() -> list[pa.Field[Any]]:
    import pyarrow as pa

    return [
        pa.field("check_id", pa.string()),
        pa.field("status", pa.string()),
        pa.field("value", pa.float64()),
        pa.field("message", pa.string()),
    ]


def _rest_of_population(
    evaluations: Mapping[str, Evaluation], population: int
) -> Mapping[str, tuple[int, int]]:
    """Return the rest of the population in each subgroup, beside the test rows.

    That is the training rows' subgroup sizes, when the training and test rows make up
    the population and the training evaluation records the size of every subgroup it
    has metrics for; otherwise ``_SUBGROUP_UNKNOWN``.
    """
    train, test = evaluations.get("train"), evaluations.get("test")
    if train is None or test is None:
        return _SUBGROUP_UNKNOWN
    (n_train, _), (n_test, _) = train._counts(), test._counts()
    if n_train is None or n_test is None or n_train + n_test != population:
        return _SUBGROUP_UNKNOWN
    rows = train.subgroups.to_pylist()
    recorded = {row["subgroup"] for row in rows}
    evaluated = {s for s in train.metrics.column("subgroup").to_pylist() if s is not None}
    if not evaluated <= recorded:
        return _SUBGROUP_UNKNOWN
    if any(row["n"] is None or row["n_outcomes"] is None for row in rows):
        return _SUBGROUP_UNKNOWN
    return {row["subgroup"]: (int(row["n"]), int(row["n_outcomes"])) for row in rows}


_OUTCOME_CHECKS = (
    "sample_size.events_per_parameter",
    "sample_size.overall_risk",
    "sample_size.test_outcomes",
    "sample_size.validation_outcomes",
    "population.outcome_on_first_day",
)
"""Checks whose message or value quotes numbers of outcomes or of training entries."""


_ATTRITION_CHECKS: dict[str, tuple[tuple[str, str], ...]] = {
    "follow_up.incomplete_share": (
        ("time_at_risk", "entries"),
        ("incomplete_follow_up", "removed_entries"),
    ),
    "population.outcome_before_risk": (("outcome_before_risk", "removed_entries"),),
}
"""Checks that quote attrition counts, with the (step, column) of each."""


_DIAGNOSTICS_MINIMUM = 5
"""The minimum cell count ``diagnose`` applies to its messages and values."""


def _diagnostics_as_exported(checks: list[Row]) -> pa.Table:
    """Return the diagnostics of a result read back from an export as the export showed them."""
    import pyarrow as pa

    rows = [
        {
            "check_id": check["id"],
            "status": check["status"],
            "value": check["value"],
            "message": check["message"] or None,
        }
        for check in checks
    ]
    return pa.Table.from_pylist(rows, schema=pa.schema(_diagnostic_fields()))


def _subgroup_sizes(rows: list[Row]) -> pa.Table:
    import pyarrow as pa

    fields: list[pa.Field[Any]] = [
        pa.field("subgroup", pa.string()),
        pa.field("n", pa.int64()),
        pa.field("n_outcomes", pa.int64()),
    ]
    schema = pa.schema(fields)
    return pa.Table.from_pylist(rows, schema=schema)


def _diagnostic_rows(
    checks: list[Row],
    *,
    attrition: list[Row],
    outcomes_withheld: bool,
    min_cell_count: int,
) -> list[Row]:
    """Return the diagnostic rows, with message and value blanked where they could leak.

    ``diagnose`` hides counts below 5 itself. Above that minimum every message and
    value is blanked. A check quoting outcome or training counts is blanked when any of
    them is withheld elsewhere in the export; a check quoting an attrition count is
    blanked when the exported attrition blanks that count.
    """
    steps = {row["step"]: row for row in attrition}
    rows = []
    for check in checks:
        row = {
            "check_id": check["id"],
            "status": check["status"],
            "value": check["value"],
            "message": check["message"],
        }
        quoted = _ATTRITION_CHECKS.get(check["id"], ())
        if (
            min_cell_count > _DIAGNOSTICS_MINIMUM
            or (outcomes_withheld and check["id"] in _OUTCOME_CHECKS)
            or any(step in steps and steps[step][column] is None for step, column in quoted)
        ):
            _blank(row, ("value", "message"))
        rows.append(row)
    return rows


@dataclass(frozen=True, slots=True)
class ShareableValidation:
    """What may be shown of a validation result, in an export or a report.

    Built by `shareable_validation`, whose docstring gives the rules.

    Attributes:
        n: Entries in the validation population: the attrition's last row, or the
            evaluation's size without attrition steps. Always shown, as a
            development's population size is; ``None`` only when not known (a result
            collected without either).
        n_outcomes: Entries with the outcome, or ``None`` if withheld. When it is
            ``None``, everything that depends on outcomes is withheld, the
            recalibration included.
        evaluations: What may be shown of each evaluation, by label: ``"validation"``,
            and ``"recalibrated"`` when the result carries a recalibration that is
            shown.
        attrition: Like ``Attrition.to_arrow``, through `suppress_attrition`.
        coverage: Like ``ValidationResult.coverage``, with ``validation_mean`` and
            ``status`` blanked where the mean would give a small count back, and
            ``development_mean`` as the model directory written with the same minimum
            gives it (see `_shareable_coverage`).
        diagnostics: One row per check: ``check_id``, ``status``, ``value``,
            ``message``.
        recalibration_method: The recalibration's method, or ``None`` without a
            recalibration. It is shown even when the recalibration is withheld: the
            study asked for it, and it holds no count.
        recalibration_parameters: The fitted ``"intercept"`` (and ``"slope"``), or
            ``None`` without a recalibration or when it is withheld.
    """

    n: int | None
    n_outcomes: int | None
    evaluations: Mapping[str, ShareableEvaluation]
    attrition: pa.Table
    coverage: pa.Table
    diagnostics: pa.Table
    recalibration_method: str | None
    recalibration_parameters: Mapping[str, float] | None
    recalibration_reference_horizon: int | None = None


def shareable_validation(
    result: ValidationResult, *, min_cell_count: int = 5
) -> ShareableValidation:
    """Return what may be shown of a validation result (ADR 0011).

    The validation's evaluation follows the rules of `shareable_evaluation`, and so
    does the recalibrated evaluation. Across tables:

    - Outcome counts are all or nothing, as in a development (the same function,
      `_withhold_across_labels`, decides). The attrition's last row, the
      ``"validation"`` evaluation and the ``"recalibrated"`` evaluation describe the
      same entries, so if any of them has from 1 to ``min_cell_count - 1`` entries with
      or without the outcome, everything that depends on outcomes is withheld
      together: the outcome counts of the attrition, both evaluations with all their
      tables, the diagnostics that quote outcome counts, and the recalibration.
    - The recalibration (its parameters, its evaluation and the recalibrated model) is
      shown only when the outcome counts are. With the group sizes and mean risks of
      the calibration table, the fitted intercept gives the number of outcomes back:
      the intercept is fitted so that the recalibrated risks add up to the outcome
      count.
    - ``attrition`` is `suppress_attrition`; ``diagnostics`` is
      `_diagnostic_rows`.
    - ``coverage``: see `_shareable_coverage`.
    - Subgroups are shown with their own rules (`_shareable_subgroups`, without a
      rest of the population: every entry is evaluated). The two evaluations have the
      same entries, so their subgroup sizes are the same numbers, blanked alike.
    - The subgroup sizes by sex and age band and the coverage's levels of sex and age
      group count the same people: `suppress_across_tables` blanks what the two
      give back together.
    - The ``"recalibrated"`` evaluation shows no threshold table and no calibration
      groups. Their rows count the same people as the validation's, at cutoffs that the
      shown recalibration maps onto the original scale (the recalibrated risks keep
      nearly the original order), so a validation threshold row minus a recalibrated
      threshold row or a recalibrated group and the groups above it is often the
      people between two known risks. Its metrics and its smoothed curve are shown.
    - A recalibration that an export withheld (on a result read back from it) is
      shown as withheld again: its method, without parameters.

    A result read back from an export is shown as the export showed it, at the
    export's minimum or a smaller one (see `_read_back`).

    Args:
        result: The validation result.
        min_cell_count: The smallest count that may be shown. ``0`` or ``1`` shows
            everything, unchanged.

    Returns:
        The tables as they may be shown.

    Raises:
        SpecError: If ``min_cell_count`` is negative.
        DataError: If the result was read back from an export written with a smaller
            minimum.

    Example:
        >>> shared = shareable_validation(validation, min_cell_count=5)  # doctest: +SKIP
        >>> shared.evaluations["validation"].n_outcomes  # doctest: +SKIP
    """
    import pyarrow as pa

    check_minimum(min_cell_count)
    recalibration = result.recalibration
    evaluations: dict[str, Evaluation] = {"validation": result.evaluation}
    if recalibration is not None:
        evaluations["recalibrated"] = recalibration.evaluation
    method = result._recalibration_withheld if recalibration is None else recalibration.method
    ref_h = (
        result._recalibration_withheld_horizon
        if recalibration is None
        else recalibration.reference_horizon
    )
    n, e = result.evaluation._counts()
    attrition_rows = result.attrition.to_arrow().to_pylist()
    population = attrition_rows[-1]["entries"] if attrition_rows else n
    diagnostic_schema = pa.schema(_diagnostic_fields())
    if _read_back(result._exported_minimum, min_cell_count, "validation result"):
        shown = {label: _as_exported(evaluation) for label, evaluation in evaluations.items()}
        return ShareableValidation(
            n=population,
            n_outcomes=e,
            evaluations=shown,
            attrition=result.attrition.to_arrow(),
            coverage=result.coverage,
            diagnostics=_diagnostics_as_exported(result.diagnostics.to_arrow().to_pylist()),
            recalibration_method=method,
            recalibration_parameters=None
            if recalibration is None
            else dict(recalibration.parameters),
            recalibration_reference_horizon=ref_h,
        )
    if min_cell_count <= 1:
        withheld = {label: _Withheld() for label in evaluations}
        outcomes_withheld = False
        recal_withheld = False
    else:
        withheld = _withhold_across_labels(
            {label: evaluation._counts() for label, evaluation in evaluations.items()},
            (n or 0, e),
            min_cell_count,
        )
        outcomes_withheld = any(w.outcomes for w in withheld.values())
        sup_h = _suppressed_horizons(result.evaluation, min_cell_count)
        recal_withheld = outcomes_withheld or (ref_h is not None and ref_h in sup_h)
    shared = {
        label: _shareable(evaluation, min_cell_count, withheld[label], rest=None)
        for label, evaluation in evaluations.items()
        if label == "validation" or not recal_withheld
    }
    coverage = result.coverage
    if min_cell_count > 1:
        coverage, sizes = _shareable_coverage(
            result,
            shared["validation"].subgroups,
            population=(n, None if outcomes_withheld else e),
            min_cell_count=min_cell_count,
        )
        for label, evaluation in shared.items():
            raw_eval = evaluations[label]
            eval_sup_h = _suppressed_horizons(raw_eval, min_cell_count)
            allowed_sub_h = _allowed_subgroup_horizons(raw_eval, sizes, eval_sup_h, min_cell_count)
            shared[label] = dataclasses.replace(
                evaluation,
                subgroups=sizes,
                metrics=_shareable_metrics(
                    raw_eval.metrics,
                    sizes,
                    withheld[label],
                    suppressed_horizons=eval_sup_h,
                    allowed_subgroup_horizons=allowed_sub_h,
                    last_horizon=raw_eval._last_horizon(),
                ),
            )
    if "recalibrated" in shared:
        shared["recalibrated"] = _without_recalibrated_rows(shared["recalibrated"])
    attrition = suppress_attrition(
        result.attrition.to_arrow(),
        min_cell_count=min_cell_count,
        withhold_outcomes=outcomes_withheld,
    )
    diagnostics = _diagnostic_rows(
        result.diagnostics.to_arrow().to_pylist(),
        attrition=attrition.to_pylist(),
        outcomes_withheld=outcomes_withheld,
        min_cell_count=min_cell_count,
    )
    parameters = None
    if recalibration is not None and not recal_withheld:
        parameters = dict(recalibration.parameters)
    return ShareableValidation(
        n=population,
        n_outcomes=None if outcomes_withheld else e,
        evaluations=shared,
        attrition=attrition,
        coverage=coverage,
        diagnostics=pa.Table.from_pylist(diagnostics, schema=diagnostic_schema),
        recalibration_method=method,
        recalibration_parameters=parameters,
        recalibration_reference_horizon=ref_h,
    )


def _finite(value: Any) -> float | None:  # noqa: ANN401
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _shareable_coverage(
    result: ValidationResult,
    subgroups: pa.Table,
    *,
    population: tuple[int | None, int | None],
    min_cell_count: int,
) -> tuple[pa.Table, pa.Table]:
    """Blank the coverage's validation means that would give a small count back.

    A covariate's ``validation_mean`` is the number of entries with it divided by the
    number of entries (or, for a covariate whose absence does not mean zero, the mean
    of the few who have it). It is shown only when the number of entries with the
    covariate and the number without are each zero or at least ``min_cell_count``, and
    the levels of a demographic variable that the coverage shows leave no small rest
    against the number of entries: the rule of `suppress_covariate_summary` with
    the outcome columns withheld, applied to the entries with each covariate of the
    coverage (``PredictionData.covariate_summary``). Then the coverage's levels of sex
    and age group (a covariate the model does not use has no row, but its people are
    still in their band) are checked with the validation's subgroup sizes by
    `suppress_across_tables`, which may blank levels of either. Where a level is
    blanked, the mean and the status are. ``"absent"`` (nobody has it) is shown: zero is
    allowed.

    Without the validation data (a result saved without it), the counts are the means
    times the number of entries where that is a whole number; a mean that is not (a
    covariate whose absence does not mean zero) is blanked.

    ``development_mean`` is the mean in the covariate summary of the model directory
    written with this minimum (``Model.save``), so that the table and the model agree;
    where that summary blanks it, a ``"shifted"`` status becomes ``"present"``, as in a
    coverage computed without a development mean.

    Returns the coverage and the subgroup sizes.
    """
    import pyarrow as pa

    coverage = result.coverage
    development = result.model.development
    saved = suppress_covariate_summary(
        development.covariate_summary,
        n=development.n,
        n_outcomes=development.n_outcomes,
        min_cell_count=min_cell_count,
        withhold_outcomes=model_outcomes_withheld(development, min_cell_count=min_cell_count),
    )
    development_means = {
        int(i): _finite(m)
        for i, m in zip(
            saved.column("covariate_id").to_pylist(), saved.column("mean").to_pylist(), strict=True
        )
        if i is not None
    }
    rows = coverage.to_pylist()
    data = result._data
    entries = population[0]
    counts: dict[Any, int] = {}
    if data is not None:
        entries = data.population.num_rows
        summary = data.covariate_summary()
        for i, count in zip(
            summary.column("covariate_id").to_pylist(),
            summary.column("count").to_pylist(),
            strict=True,
        ):
            if count is not None:
                counts[i] = int(count)
    else:
        for row in rows:
            mean = _finite(row["validation_mean"])
            if mean is not None and entries:
                count = mean * entries
                if abs(count - round(count)) < 1e-6:
                    counts[row["covariate_id"]] = round(count)
    # One row per covariate of the coverage, with the entries that have it.
    shown = pa.table(
        {
            "covariate_id": pa.array([row["covariate_id"] for row in rows], pa.int64()),
            "analysis": pa.array([row["analysis"] for row in rows], pa.string()),
            "name": pa.array([row["name"] for row in rows], pa.string()),
            "count": pa.array(
                [
                    0 if row["status"] == "absent" else counts.get(row["covariate_id"])
                    for row in rows
                ],
                pa.int64(),
            ),
            **{
                name: pa.array([None] * len(rows), pa.float64())
                for name in (*_SUMMARY_DEPENDENTS, "count_outcome", "count_no_outcome")
            },
        }
    )
    here = suppress_covariate_summary(
        shown,
        n=entries or 0,
        n_outcomes=None,
        min_cell_count=min_cell_count,
        withhold_outcomes=True,
    )
    here, sizes = suppress_across_tables(
        here,
        subgroups,
        population=population,
        part=population,
        min_cell_count=min_cell_count,
    )
    blanked = [count is None for count in here.column("count").to_pylist()]
    for row, hidden in zip(rows, blanked, strict=True):
        row["development_mean"] = development_means.get(int(row["covariate_id"]))
        if hidden:
            row["validation_mean"] = None
            row["status"] = None
        if row["development_mean"] is None and row["status"] == "shifted":
            row["status"] = "present"
    schema = pa.schema([field.with_nullable(True) for field in coverage.schema])
    return pa.Table.from_pylist(rows, schema), sizes


_RECALIBRATION_SCHEMA = "prognos.recalibration/1.0"
