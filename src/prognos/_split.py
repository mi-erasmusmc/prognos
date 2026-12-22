"""Splitting a population into a test set and cross-validation folds, by person."""

from __future__ import annotations

import dataclasses
import datetime as _dt
import html
import logging
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np

from prognos._data import PredictionData
from prognos._db.population import sample_persons_outcome_aware
from prognos._errors import (
    DataError,
    SpecError,
    check_optional_date,
    expect,
    expect_count,
    message,
)
from prognos._progress import safe_log_count, safe_outcome_count
from prognos._seeds import derive_seed, hash_uniform

if TYPE_CHECKING:
    import pyarrow as pa
    from numpy.typing import NDArray

__all__ = ["LearningCurvePartitions", "Partition", "Split", "split"]

logger = logging.getLogger("prognos")


@dataclass(frozen=True, slots=True, kw_only=True)
class Split:
    """How to divide a population for internal validation.

    A person is never in more than one part: all of a person's cohort entries go to the
    test set or to the same fold.

    Args:
        test_fraction: Share of people held out as the test set. ``0`` means no test set.
        folds: Number of cross-validation folds within the training set.
        method: ``"random"`` assigns people at random. ``"temporal"`` puts the people
            with the latest index dates in the test set: people are ordered by their
            latest index date and the last ``test_fraction`` of them are test people.
            The split date is the earliest latest index date among the test people. The
            test set holds only entries on or after the split date; a test person's
            earlier entries are ``"unused"``, so they are neither tested nor trained on
            and no person is in two parts. Folds within the training set are random by
            person under both methods.
        gap_days: For ``"temporal"``: training entries whose time-at-risk would reach
            into the test period are left out (``"unused"``): an entry is used for
            training only if its index date plus ``gap_days`` is before the split date.
            ``None`` uses the last day of the time-at-risk.
        split_date: For ``"temporal"``: optional explicit calendar cutoff date (ISO
            ``"YYYY-MM-DD"`` or `datetime.date`). When given, people with any entry on
            or after ``split_date`` form the test set (their earlier entries become
            ``"unused"``), and people whose latest index date is before ``split_date``
            are eligible for training (subject to ``gap_days``). Overrides
            ``test_fraction``.
        stratify: For ``"random"``: keep the share of people with the outcome the same
            in every part. When false, each person is assigned from a hash of their
            ``person_id`` and the seed, so the same people are in the test set across
            variants of a problem and across reruns.
        max_training_outcomes: Optional upper bound on outcome-positive entries in the
            training set (outcome-aware subsampling, John et al. 2022). When the
            training set would otherwise exceed this cap, whole outcome-positive people
            are sampled up to the cap together with the matching share of outcome-negative
            people so true outcome prevalence is preserved. Under ``method="random"`` the
            unselected people go to ``"test"`` (or ``"unused"`` when ``test_fraction=0``);
            under ``method="temporal"`` the future test set is kept intact and unselected
            pre-cutoff people become ``"unused"``. Requires ``stratify=True`` and at least
            ``folds`` outcomes.
        max_training_persons: Optional upper bound on total training entries/persons
            (used with ``fixed_test=True`` for person-budget learning curves).
        fixed_test: When ``True``, draw the outer test set first (invariant across
            learning-curve budgets and orderings) and route unselected training rows to
            ``"unused"``.
        training_ordering_seed: Seed governing the nested training prefix permutation
            when ``fixed_test=True``.
        training_stratify: When ``True`` (default), stratify nested training prefixes by
            outcome so prevalence stays unbiased across learning-curve budgets.
        outer_folds: Optional number of mutually exclusive outer folds (at least 2) for
            nested cross-validation. Must be paired with ``outer_fold``.
        outer_fold: Zero-based index of the outer fold held out as ``"test"``
            (``0 <= outer_fold < outer_folds``); the remaining ``outer_folds - 1`` outer
            folds are partitioned into ``folds`` inner cross-validation folds.

    With three folds, each model fitted during tuning uses two thirds of the training
    set; the final model is fitted on the whole training set.

    Raises:
        SpecError: If a value is out of range.
    """

    test_fraction: float = 0.25
    folds: int = 3
    method: Literal["random", "temporal"] = "random"
    gap_days: int | None = None
    split_date: str | _dt.date | None = field(default=None, metadata={"omit_if_default": True})
    stratify: bool = True
    max_training_outcomes: int | None = None
    max_training_persons: int | None = field(default=None, metadata={"omit_if_default": True})
    fixed_test: bool = field(default=False, metadata={"omit_if_default": True})
    training_ordering_seed: int | None = field(default=None, metadata={"omit_if_default": True})
    training_stratify: bool = field(default=True, metadata={"omit_if_default": True})
    outer_folds: int | None = field(default=None, metadata={"omit_if_default": True})
    outer_fold: int | None = field(default=None, metadata={"omit_if_default": True})

    def __post_init__(self) -> None:
        tf = self.test_fraction
        if isinstance(tf, bool) or not isinstance(tf, int | float) or not 0 <= tf < 1:
            raise SpecError(
                message(
                    "test_fraction must be a number from 0 up to, but not including, 1.",
                    "It is the share of people held out as the test set; some must remain "
                    "for training.",
                    "Pass, for example, 0.25, or 0 for no test set.",
                    tf,
                )
            )
        if isinstance(self.folds, bool) or not isinstance(self.folds, int) or self.folds < 2:
            raise SpecError(
                message(
                    "folds must be an integer of at least 2.",
                    "Cross-validation needs at least two folds to hold one out.",
                    "Pass, for example, folds=3.",
                    self.folds,
                )
            )
        if self.method not in ("random", "temporal"):
            raise SpecError(
                message(
                    "method must be 'random' or 'temporal'.",
                    "These are the two ways prognos assigns people to the test set.",
                    "Pass one of them.",
                    self.method,
                )
            )
        if self.gap_days is not None:
            gap = self.gap_days
            if isinstance(gap, bool) or not isinstance(gap, int) or gap < 0:
                raise SpecError(
                    message(
                        "gap_days must be a whole number of days, at least 0, or None.",
                        "It is the number of days between training entries and the test period.",
                        "Pass a non-negative integer, or None to use the time-at-risk.",
                        gap,
                    )
                )
            if self.method != "temporal":
                raise SpecError(
                    message(
                        "gap_days is set but method is 'random'.",
                        "The gap separates training entries from a later test period, which "
                        "only the temporal method has.",
                        "Use method='temporal', or leave gap_days as None.",
                        gap,
                    )
                )
        resolved_split_date = check_optional_date("Split", "split_date", self.split_date)
        if resolved_split_date is not None:
            if self.method != "temporal":
                raise SpecError(
                    message(
                        "split_date is set but method is 'random'.",
                        "A fixed calendar cutoff only applies to temporal splits.",
                        "Use method='temporal', or leave split_date as None.",
                        resolved_split_date,
                    )
                )
            if tf != 0.25:
                raise SpecError(
                    message(
                        "split_date cannot be combined with a custom test_fraction.",
                        "split_date determines the held-out test set from that date onward, so "
                        "test_fraction would be ignored.",
                        "Leave test_fraction at its default when using split_date, or omit "
                        "split_date.",
                        {"split_date": resolved_split_date, "test_fraction": tf},
                    )
                )
        object.__setattr__(self, "split_date", resolved_split_date)
        if not isinstance(self.stratify, bool):
            raise SpecError(
                message(
                    "stratify must be True or False.",
                    "It says whether every part keeps the share of people with the outcome.",
                    "Pass a bool.",
                    self.stratify,
                )
            )
        if not isinstance(self.fixed_test, bool):
            raise SpecError(
                message(
                    "fixed_test must be True or False.",
                    "When True, the outer test set is held fixed while training rows are "
                    "subsampled.",
                    "Pass a bool.",
                    self.fixed_test,
                )
            )
        if not isinstance(self.training_stratify, bool):
            raise SpecError(
                message(
                    "training_stratify must be True or False.",
                    "It controls whether fixed-test training subsampling stratifies by outcome.",
                    "Pass a bool.",
                    self.training_stratify,
                )
            )
        if self.training_ordering_seed is not None:
            expect_count(
                self.training_ordering_seed,
                function="Split",
                argument="training_ordering_seed",
                minimum=0,
            )
        if self.max_training_outcomes is not None and self.max_training_persons is not None:
            raise SpecError(
                message(
                    "max_training_outcomes and max_training_persons cannot both be set.",
                    "Choose either an outcome budget or a person budget for training subsampling.",
                    "Pass only one of max_training_outcomes or max_training_persons.",
                    {
                        "max_training_outcomes": self.max_training_outcomes,
                        "max_training_persons": self.max_training_persons,
                    },
                )
            )
        if self.max_training_persons is not None:
            mtp = self.max_training_persons
            if isinstance(mtp, bool) or not isinstance(mtp, int) or mtp < self.folds:
                raise SpecError(
                    message(
                        f"max_training_persons must be an integer of at least folds "
                        f"({self.folds}), or None.",
                        "Each cross-validation fold needs at least one person.",
                        f"Pass an integer >= {self.folds}, or None.",
                        mtp,
                    )
                )
        if self.max_training_outcomes is not None:
            mto = self.max_training_outcomes
            if isinstance(mto, bool) or not isinstance(mto, int) or mto < self.folds:
                raise SpecError(
                    message(
                        f"max_training_outcomes must be an integer of at least folds "
                        f"({self.folds}), or None.",
                        "Each cross-validation fold needs at least one outcome.",
                        f"Pass an integer >= {self.folds} (for example 5000), or None.",
                        mto,
                    )
                )
            if not self.fixed_test and not self.stratify:
                raise SpecError(
                    message(
                        "max_training_outcomes requires stratify=True.",
                        "Outcome-aware subsampling selects outcome-positive and "
                        "outcome-negative people separately to preserve true prevalence.",
                        "Set stratify=True (or fixed_test=True), or leave max_training_outcomes "
                        "as None.",
                        self.stratify,
                    )
                )
        if (self.outer_folds is None) != (self.outer_fold is None):
            raise SpecError(
                message(
                    "outer_folds and outer_fold must both be set together.",
                    "Nested cross-validation requires the total outer fold count and the "
                    "zero-based index of the held-out outer fold.",
                    "Pass e.g. Split(outer_folds=5, outer_fold=0, folds=3), or omit both.",
                    {"outer_folds": self.outer_folds, "outer_fold": self.outer_fold},
                )
            )
        if self.outer_folds is not None:
            assert self.outer_fold is not None
            of, oi = self.outer_folds, self.outer_fold
            if isinstance(of, bool) or not isinstance(of, int) or of < 2:
                raise SpecError(
                    message(
                        "outer_folds must be an integer of at least 2.",
                        "Nested cross-validation needs at least two outer folds.",
                        "Pass e.g. outer_folds=5.",
                        of,
                    )
                )
            if isinstance(oi, bool) or not isinstance(oi, int) or not (0 <= oi < of):
                raise SpecError(
                    message(
                        f"outer_fold must be between 0 and outer_folds - 1 ({of - 1}).",
                        "outer_fold selects which outer fold is held out as the test set.",
                        f"Pass an integer from 0 to {of - 1}.",
                        oi,
                    )
                )
            if self.method != "random":
                raise SpecError(
                    message(
                        "outer_folds can only be used with method='random'.",
                        "Nested K-fold cross-validation partitions people across K outer folds.",
                        "Use method='random' with outer_folds, or omit outer_folds for "
                        "temporal splits.",
                        self.method,
                    )
                )
            if (
                self.fixed_test
                or self.max_training_outcomes is not None
                or self.max_training_persons is not None
            ):
                raise SpecError(
                    message(
                        "outer_folds cannot be combined with fixed_test or training subsampling.",
                        "Nested cross-validation uses each outer fold directly as the test set.",
                        "Use outer_folds alone for nested CV, or Partition.learning_curve for "
                        "learning-curve subsampling.",
                        {
                            "outer_folds": self.outer_folds,
                            "fixed_test": self.fixed_test,
                            "max_training_outcomes": self.max_training_outcomes,
                            "max_training_persons": self.max_training_persons,
                        },
                    )
                )


_PART = re.compile(r"test|unused|fold_(0|[1-9][0-9]*)")
_TEST = -1
_UNUSED = -2


class Partition:
    """Which part each cohort entry belongs to: the test set, a fold, or unused."""

    __slots__ = ("_fold", "_n_folds", "_row_id", "_table")

    _table: pa.Table
    _row_id: NDArray[np.int64]
    _fold: NDArray[np.int64]
    _n_folds: int

    def __repr__(self) -> str:
        return f"Partition(entries={self._row_id.size}, n_folds={self._n_folds})"

    def _summary_parts(self) -> list[tuple[str, int]]:
        n_train = int(np.count_nonzero(self._fold >= 0))
        n_test = int(np.count_nonzero(self._fold == _TEST))
        n_unused = int(np.count_nonzero(self._fold == _UNUSED))
        parts: list[tuple[str, int]] = [
            (f"train ({self._n_folds} folds)", n_train),
            ("test", n_test),
        ]
        if n_unused > 0:
            parts.append(("unused", n_unused))
        return parts

    def __str__(self) -> str:
        """Return a plain-text summary of the partition sizes (suppressing small counts)."""
        total = int(self._row_id.size)
        parts = self._summary_parts()
        width = max(len(label) for label, _ in parts)
        lines = [f"Partition: {safe_log_count(total)} entries across {self._n_folds} folds"]
        for label, count in parts:
            lines.append(f"  {label:<{width}}  {safe_log_count(count)}")
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        total = int(self._row_id.size)
        rows = "".join(
            f"<tr><td>{html.escape(label)}</td>"
            f"<td style='text-align:right'>{html.escape(safe_log_count(count))}</td></tr>"
            for label, count in self._summary_parts()
        )
        return (
            f"<p><strong>Partition</strong>: {html.escape(safe_log_count(total))} entries "
            f"across {self._n_folds} folds</p>"
            "<table><thead><tr><th>part</th><th style='text-align:right'>entries</th>"
            f"</tr></thead><tbody>{rows}</tbody></table>"
        )

    @classmethod
    def _create(cls, table: pa.Table) -> Partition:
        """Check a table ``row_id``, ``person_id``, ``part`` and wrap it.

        A person may have unused entries next to entries in one other part, but never
        entries in two different used parts.
        """
        import pyarrow as pa

        if not isinstance(table, pa.Table):
            hint = (
                "Convert it first with pyarrow.Table.from_pandas(df)."
                if type(table).__name__ == "DataFrame"
                else "Pass a pyarrow.Table with columns row_id, person_id and part."
            )
            raise DataError(
                message(
                    "The partition table must be a pyarrow.Table.",
                    f"Got a {type(table).__name__} instead of a PyArrow table.",
                    hint,
                    type(table).__name__,
                )
            )
        missing = [c for c in ("row_id", "person_id", "part") if c not in table.column_names]
        if missing:
            raise DataError(
                message(
                    f"The partition table lacks the columns {missing}.",
                    "A partition assigns each row_id of a person_id to a part.",
                    "Pass a table with columns row_id, person_id and part.",
                    table.column_names,
                )
            )
        empty = [c for c in ("row_id", "person_id", "part") if table.column(c).null_count]
        if empty:
            raise DataError(
                message(
                    f"The partition has missing values in {empty}.",
                    "Every cohort entry needs its row_id, its person_id and its part: "
                    "without the person, the rule that no person is in two parts cannot be "
                    "checked.",
                    "Fill the column for every row, for example from data.population.",
                    {c: table.column(c).null_count for c in empty},
                )
            )
        for col_name in ("row_id", "person_id"):
            col_type = table.column(col_name).type
            if not pa.types.is_integer(col_type):
                raise DataError(
                    message(
                        f"Column {col_name} of the partition table must hold whole integers.",
                        f"Got Arrow type {col_type}, which cannot be used safely as an id.",
                        f"Cast {col_name} to an integer type (such as int64) before calling "
                        "Partition.from_arrow.",
                        str(col_type),
                    )
                )
        row_id = np.asarray(table.column("row_id").to_numpy(zero_copy_only=False), np.int64)
        person = np.asarray(table.column("person_id").to_numpy(zero_copy_only=False), np.int64)
        part_col = table.column("part")
        part_type = part_col.type
        is_str_part = (
            pa.types.is_string(part_type)
            or pa.types.is_large_string(part_type)
            or (
                pa.types.is_dictionary(part_type)
                and (
                    pa.types.is_string(part_type.value_type)
                    or pa.types.is_large_string(part_type.value_type)
                )
            )
        )
        if is_str_part:
            import pyarrow.compute as pc

            part_str_col = (
                part_col.cast(pa.string()) if not pa.types.is_string(part_type) else part_col
            )
            encoded_raw = pc.dictionary_encode(part_str_col)
            encoded = (
                encoded_raw.combine_chunks()
                if isinstance(encoded_raw, pa.ChunkedArray)
                else encoded_raw
            )
            assert isinstance(encoded, pa.DictionaryArray)
            names_list = [str(n) for n in encoded.dictionary.to_pylist()]
            codes = np.asarray(encoded.indices.to_numpy(zero_copy_only=False), dtype=np.intp)
            labels_obj: NDArray[np.object_] | None = None
        else:
            part_str_col = None
            labels_obj = np.array([str(p) for p in part_col.to_pylist()], dtype=object)
            names_arr, codes = np.unique(labels_obj, return_inverse=True)
            names_list = [str(n) for n in names_arr.tolist()]
        bad = [n for n in names_list if not _PART.fullmatch(n)]
        if bad:
            raise DataError(
                message(
                    "The partition has parts that are not 'test', 'fold_<k>' or 'unused'.",
                    "Each cohort entry is in the test set, one fold, or unused.",
                    "Rename the parts, for example R's fold index i to f'fold_{i - 1}'.",
                    bad[0],
                )
            )
        values = [
            _TEST if n == "test" else _UNUSED if n == "unused" else int(n[5:]) for n in names_list
        ]
        fold = np.array(values, dtype=np.int64)[codes]
        distinct_folds = {v for v in values if v >= 0}
        n_folds = (max(distinct_folds) + 1) if distinct_folds else 0
        if len(distinct_folds) != n_folds:
            raise DataError(
                message(
                    "The folds of the partition are not numbered from fold_0 without gaps.",
                    "Fold k is addressed by its index from 0 to n_folds - 1.",
                    "Number the folds fold_0, fold_1, and so on.",
                    sorted(n for n in names_list if n.startswith("fold_")),
                )
            )
        already_strictly_sorted = row_id.size <= 1 or bool(np.all(row_id[1:] > row_id[:-1]))
        if not already_strictly_sorted:
            order = np.argsort(row_id, kind="stable")
            row_id, person, fold = row_id[order], person[order], fold[order]
            repeated = row_id[1:] == row_id[:-1]
            if bool(np.any(repeated)):
                raise DataError(
                    message(
                        "A row_id appears more than once in the partition.",
                        "Each cohort entry belongs to exactly one part.",
                        "Pass one row per cohort entry.",
                        int(row_id[1:][repeated][0]),
                    )
                )
        else:
            order = None
        used = fold != _UNUSED
        p_used = person[used]
        if p_used.size > 1:
            if bool(np.all(p_used[1:] > p_used[:-1])):
                clash_any = False
            else:
                f_used = fold[used]
                if bool(np.all(p_used[1:] >= p_used[:-1])):
                    p, f = p_used, f_used
                else:
                    by_person = np.lexsort((f_used, p_used))
                    p, f = p_used[by_person], f_used[by_person]
                clash = (p[1:] == p[:-1]) & (f[1:] != f[:-1])
                clash_any = bool(np.any(clash))
                if clash_any:
                    n_clashing = int(np.unique(p[1:][clash]).size)
                    raise DataError(
                        message(
                            "A person appears in more than one part of the partition.",
                            "Entries of one person in two parts would leak information between "
                            "training and evaluation.",
                            "Assign all of a person's entries to the same part.",
                            f"{safe_log_count(n_clashing)} persons in multiple parts",
                        )
                    )
        partition = cls.__new__(cls)
        row_id.flags.writeable = False
        fold.flags.writeable = False
        if is_str_part:
            assert part_str_col is not None
            part_str = (
                part_str_col.take(pa.array(order, type=pa.int64()))
                if order is not None
                else part_str_col
            )
        else:
            assert labels_obj is not None
            part_str = pa.array(labels_obj if order is None else labels_obj[order], pa.string())
        stored = pa.table(
            [
                pa.array(row_id, pa.int64()),
                pa.array(person, pa.int64()),
                part_str,
            ],
            names=["row_id", "person_id", "part"],
        )
        object.__setattr__(partition, "_table", stored)
        object.__setattr__(partition, "_row_id", row_id)
        object.__setattr__(partition, "_fold", fold)
        object.__setattr__(partition, "_n_folds", n_folds)
        return partition

    def _where(self, mask: NDArray[np.bool_]) -> NDArray[np.int64]:
        out = self._row_id[mask]
        out.flags.writeable = False
        return out

    @property
    def test(self) -> NDArray[np.int64]:
        """The ``row_id`` of every entry in the test set."""
        return self._where(self._fold == _TEST)

    @property
    def train(self) -> NDArray[np.int64]:
        """The ``row_id`` of every entry in the training set."""
        return self._where(self._fold >= 0)

    @property
    def unused(self) -> NDArray[np.int64]:
        """The ``row_id`` of every entry left out of both training and test sets."""
        return self._where(self._fold == _UNUSED)

    @property
    def n_folds(self) -> int:
        """The number of cross-validation folds in the training set."""
        return self._n_folds

    def __arrow_c_stream__(self, requested_schema: object = None) -> object:
        """Export the partition table via the Arrow C Stream PyCapsule interface."""
        return self.to_arrow().__arrow_c_stream__(cast("Any", requested_schema))

    def fold(self, index: int) -> NDArray[np.int64]:
        """Return the ``row_id`` of every entry in one fold.

        Args:
            index: The fold, from ``0`` to ``n_folds - 1``.

        Raises:
            SpecError: If ``index`` is out of range.
        """
        valid = not isinstance(index, bool) and isinstance(index, int | np.integer)
        if not valid or not 0 <= index < self._n_folds:
            why = (
                "This partition has no cross-validation folds."
                if self._n_folds == 0
                else f"This partition has folds 0 to {self._n_folds - 1}."
            )
            fix = (
                "Create a partition with Split(folds=...) >= 1."
                if self._n_folds == 0
                else "Pass an index from 0 to n_folds - 1."
            )
            raise SpecError(
                message(
                    "The fold index is out of range.",
                    why,
                    fix,
                    index,
                )
            )
        return self._where(self._fold == index)

    def to_arrow(self) -> pa.Table:
        """Return a table with columns ``row_id``, ``person_id`` and ``part``.

        ``part`` is ``"test"``, ``"fold_0"``, ``"fold_1"`` and so on, or ``"unused"``.
        """
        return self._table

    @classmethod
    def nested_cv(
        cls,
        data: PredictionData,
        *,
        outer_folds: int = 5,
        inner_folds: int = 3,
        stratify: bool = True,
        seed: int = 0,
    ) -> tuple[Partition, ...]:
        """Build ``outer_folds`` disjoint person-grouped partitions for nested CV.

        Every person appears in ``part.test`` for exactly one outer partition; the remaining
        ``outer_folds - 1`` outer folds are partitioned into ``inner_folds`` cross-validation
        folds for hyperparameter tuning and fold-safe preprocessing.

        Args:
            data: Extracted `PredictionData`.
            outer_folds: Number of outer folds (at least 2; default ``5``).
            inner_folds: Number of inner CV folds per outer split (at least 2; default ``3``).
            stratify: Whether to stratify both outer and inner folds by outcome (default ``True``).
            seed: Seed controlling outer and inner fold assignments.

        Returns:
            A tuple of ``outer_folds`` `Partition` objects (one per outer fold).
        """
        expect(data, PredictionData, function="Partition.nested_cv", argument="data")
        expect_count(outer_folds, function="Partition.nested_cv", argument="outer_folds", minimum=2)
        expect_count(inner_folds, function="Partition.nested_cv", argument="inner_folds", minimum=2)
        expect_count(seed, function="Partition.nested_cv", argument="seed", minimum=0)
        return tuple(
            split(
                data,
                Split(
                    outer_folds=outer_folds,
                    outer_fold=k,
                    folds=inner_folds,
                    stratify=stratify,
                ),
                seed=seed,
            )
            for k in range(outer_folds)
        )

    @classmethod
    def from_arrow(cls, table: pa.Table) -> Partition:
        """Use an assignment made elsewhere, for example by R PatientLevelPrediction.

        Args:
            table: A table with the columns of `to_arrow`.

        Raises:
            DataError: If a column is missing or has missing values, a part is not
                ``"test"``, ``"fold_<k>"`` or ``"unused"``, a row appears twice, or a
                person appears in more than one part.
        """
        return cls._create(table)

    def subsample_train(
        self,
        data: PredictionData,
        *,
        max_outcomes: int | None = None,
        max_persons: int | None = None,
        stratify: bool = True,
        folds: int | None = None,
        ordering_seed: int = 0,
        fold_seed: int | None = None,
    ) -> Partition:
        """Return a new partition subsampling ``self.train`` while keeping ``self.test`` fixed.

        Guarantees person-level isolation, strict prefix monotonicity
        (``train(k1) <= train(k2)`` for ``k1 < k2`` with the same ``ordering_seed``, even when
        ``first_entry_only=False``), and an unchanged held-out test set. Unselected training
        entries are marked ``"unused"``.

        By default (``stratify=True``), positive and negative training persons are permuted
        independently and combined in proportion to the training outcome rate, eliminating
        Negative-Hypergeometric prevalence inflation at small outcome budgets. Pass
        ``stratify=False`` to take an unstratified arrival-stream prefix of all training
        persons.
        """
        from prognos._data import PredictionData as Data

        expect(data, Data, function="Partition.subsample_train", argument="data")
        if (max_outcomes is None) == (max_persons is None):
            raise SpecError(
                message(
                    "subsample_train requires exactly one of max_outcomes or max_persons.",
                    "Choose either an outcome budget or a person budget.",
                    "Pass max_outcomes=... or max_persons=..., not both or neither.",
                    {"max_outcomes": max_outcomes, "max_persons": max_persons},
                )
            )
        if not isinstance(stratify, bool):
            raise SpecError(
                message(
                    "stratify must be True or False.",
                    "Pass True for prevalence-preserving stratified prefixes or False for "
                    "unstratified arrival-stream prefixes.",
                    "Pass a bool.",
                    stratify,
                )
            )
        expect_count(
            ordering_seed,
            function="Partition.subsample_train",
            argument="ordering_seed",
            minimum=0,
        )
        if fold_seed is not None:
            expect_count(
                fold_seed,
                function="Partition.subsample_train",
                argument="fold_seed",
                minimum=0,
            )
        used_folds = self._n_folds if folds is None else folds
        if isinstance(used_folds, bool) or not isinstance(used_folds, int) or used_folds < 2:
            raise SpecError(
                message(
                    "folds must be an integer of at least 2.",
                    "Cross-validation needs at least two folds.",
                    "Pass folds >= 2.",
                    used_folds,
                )
            )
        if max_outcomes is not None:
            if (
                isinstance(max_outcomes, bool)
                or not isinstance(max_outcomes, int)
                or max_outcomes < 1
            ):
                raise SpecError(
                    message(
                        "max_outcomes must be a positive integer.",
                        "Pass the target number of training outcomes.",
                        "Pass a positive integer >= folds.",
                        max_outcomes,
                    )
                )
            if max_outcomes < used_folds:
                raise SpecError(
                    message(
                        f"max_outcomes ({max_outcomes}) must be at least folds ({used_folds}).",
                        "Each fold needs at least one outcome-positive person.",
                        f"Pass max_outcomes >= {used_folds}.",
                        max_outcomes,
                    )
                )
        if max_persons is not None:
            if isinstance(max_persons, bool) or not isinstance(max_persons, int) or max_persons < 1:
                raise SpecError(
                    message(
                        "max_persons must be a positive integer.",
                        "Pass the target number of training persons.",
                        "Pass a positive integer >= folds.",
                        max_persons,
                    )
                )
            if max_persons < used_folds:
                raise SpecError(
                    message(
                        f"max_persons ({max_persons}) must be at least folds ({used_folds}).",
                        "Each fold needs at least one person.",
                        f"Pass max_persons >= {used_folds}.",
                        max_persons,
                    )
                )
        return _subsample_partition(
            self,
            data.population,
            max_outcomes=max_outcomes,
            max_persons=max_persons,
            stratify=stratify,
            folds=used_folds,
            ordering_seed=ordering_seed,
            fold_seed=ordering_seed if fold_seed is None else fold_seed,
        )

    def learning_curve(
        self,
        data: PredictionData,
        *,
        outcome_budgets: Sequence[int] | None = None,
        person_budgets: Sequence[int] | None = None,
        orderings: int = 5,
        stratify: bool = True,
        folds: int | None = None,
        seed: int = 0,
    ) -> LearningCurvePartitions:
        """Generate nested learning-curve partitions on ``self.train`` with ``self.test`` fixed.

        Returns a `LearningCurvePartitions` mapping keyed by ``(budget, ordering)`` where
        ``ordering`` runs from ``0`` to ``orderings - 1``. Within each ordering, training
        rows nest strictly as budget increases while ``base.test`` stays identical.
        """
        from prognos._data import PredictionData as Data

        expect(data, Data, function="Partition.learning_curve", argument="data")
        if (outcome_budgets is None) == (person_budgets is None):
            raise SpecError(
                message(
                    "learning_curve requires exactly one of outcome_budgets or person_budgets.",
                    "Specify either outcome budgets (e.g. [50, 100, 500]) or person budgets.",
                    "Pass outcome_budgets=[...] or person_budgets=[...], not both.",
                    {"outcome_budgets": outcome_budgets, "person_budgets": person_budgets},
                )
            )
        expect_count(
            orderings, function="Partition.learning_curve", argument="orderings", minimum=1
        )
        expect_count(seed, function="Partition.learning_curve", argument="seed", minimum=0)
        raw_budgets = outcome_budgets if outcome_budgets is not None else person_budgets
        assert raw_budgets is not None
        if (
            isinstance(raw_budgets, (str, bytes))
            or not isinstance(raw_budgets, Sequence)
            or not raw_budgets
        ):
            raise SpecError(
                message(
                    "Budgets must be a non-empty sequence of positive integers.",
                    "Each budget defines one point on the learning curve.",
                    "Pass e.g. outcome_budgets=[50, 100, 250].",
                    raw_budgets,
                )
            )
        bad = [b for b in raw_budgets if isinstance(b, bool) or not isinstance(b, int) or b < 1]
        if bad:
            raise SpecError(
                message(
                    "Every budget must be a positive integer.",
                    "Found invalid budget value(s).",
                    "Pass positive whole numbers such as [50, 100, 250].",
                    bad,
                )
            )
        budgets = tuple(sorted({int(b) for b in raw_budgets}))
        budget_kind: Literal["outcomes", "persons"] = (
            "outcomes" if outcome_budgets is not None else "persons"
        )
        items: dict[tuple[int, int], Partition] = {}
        for ordering in range(orderings):
            ord_seed = derive_seed(seed, f"learning_curve.ordering_{ordering}")
            for budget in budgets:
                f_seed = derive_seed(ord_seed, f"budget_{budget}")
                part = self.subsample_train(
                    data,
                    max_outcomes=budget if budget_kind == "outcomes" else None,
                    max_persons=budget if budget_kind == "persons" else None,
                    stratify=stratify,
                    folds=folds,
                    ordering_seed=ord_seed,
                    fold_seed=f_seed,
                )
                items[(budget, ordering)] = part
        return LearningCurvePartitions._create(
            base=self,
            budgets=budgets,
            budget_kind=budget_kind,
            orderings=orderings,
            stratify=stratify,
            seed=seed,
            partitions=items,
        )


class LearningCurvePartitions(Mapping[tuple[int, int], Partition]):
    """Read-only mapping of ``(budget, ordering) -> Partition`` sharing one fixed test set."""

    __slots__ = (
        "_base",
        "_budget_kind",
        "_budgets",
        "_orderings",
        "_partitions",
        "_seed",
        "_stratify",
    )

    _base: Partition
    _budgets: tuple[int, ...]
    _budget_kind: Literal["outcomes", "persons"]
    _orderings: int
    _stratify: bool
    _seed: int
    _partitions: dict[tuple[int, int], Partition]

    @classmethod
    def _create(
        cls,
        *,
        base: Partition,
        budgets: tuple[int, ...],
        budget_kind: Literal["outcomes", "persons"],
        orderings: int,
        stratify: bool,
        seed: int,
        partitions: dict[tuple[int, int], Partition],
    ) -> LearningCurvePartitions:
        self = object.__new__(cls)
        self._base = base
        self._budgets = budgets
        self._budget_kind = budget_kind
        self._orderings = orderings
        self._stratify = stratify
        self._seed = seed
        self._partitions = dict(partitions)
        return self

    @property
    def base(self) -> Partition:
        """The base partition whose test set is shared by every slice."""
        return self._base

    @property
    def budgets(self) -> tuple[int, ...]:
        """Sorted learning-curve budgets."""
        return self._budgets

    @property
    def budget_kind(self) -> Literal["outcomes", "persons"]:
        """Whether budgets cap ``"outcomes"`` or ``"persons"``."""
        return self._budget_kind

    @property
    def orderings(self) -> int:
        """Number of independent training orderings."""
        return self._orderings

    @property
    def stratify(self) -> bool:
        """Whether training prefixes are outcome-stratified."""
        return self._stratify

    @property
    def seed(self) -> int:
        """Base seed used to draw orderings and fold assignments."""
        return self._seed

    def __getitem__(self, key: tuple[int, int]) -> Partition:
        return self._partitions[key]

    def __iter__(self) -> Iterator[tuple[int, int]]:
        return iter(self._partitions)

    def __len__(self) -> int:
        return len(self._partitions)

    def to_arrow(self) -> pa.Table:
        """Return a summary Arrow table with one row per ``(budget, ordering)`` slice."""
        import pyarrow as pa

        rows = []
        for (budget, ordering), part in self._partitions.items():
            rows.append(
                {
                    "budget": int(budget),
                    "budget_kind": self._budget_kind,
                    "ordering": int(ordering),
                    "n_train": int(part.train.size),
                    "n_test": int(part.test.size),
                    "n_unused": int(part.unused.size),
                    "n_folds": int(part.n_folds),
                }
            )
        return pa.Table.from_pylist(
            rows,
            schema=pa.schema(
                [
                    ("budget", pa.int64()),
                    ("budget_kind", pa.string()),
                    ("ordering", pa.int64()),
                    ("n_train", pa.int64()),
                    ("n_test", pa.int64()),
                    ("n_unused", pa.int64()),
                    ("n_folds", pa.int64()),
                ]
            ),
        )

    def __arrow_c_stream__(self, requested_schema: object = None) -> object:
        return self.to_arrow().__arrow_c_stream__(cast("Any", requested_schema))

    def __repr__(self) -> str:
        return (
            f"LearningCurvePartitions(budget_kind={self._budget_kind!r}, "
            f"budgets={list(self._budgets)}, orderings={self._orderings}, "
            f"stratify={self._stratify})"
        )


def _subsample_partition(
    base: Partition,
    population: pa.Table,
    *,
    max_outcomes: int | None,
    max_persons: int | None,
    stratify: bool,
    folds: int,
    ordering_seed: int,
    fold_seed: int,
) -> Partition:
    """Subsample ``base.train`` strictly over training rows while keeping ``base.test`` fixed."""
    import pyarrow as pa

    pop_r = np.asarray(population.column("row_id").to_numpy(zero_copy_only=False), dtype=np.int64)
    pop_p = np.asarray(
        population.column("person_id").to_numpy(zero_copy_only=False), dtype=np.int64
    )
    pop_y = np.asarray(population.column("outcome").to_numpy(zero_copy_only=False), dtype=np.bool_)

    # Validate partition belongs to population (fast O(N) path)
    part_tbl = base.to_arrow()
    part_r = np.asarray(part_tbl.column("row_id").to_numpy(zero_copy_only=False), dtype=np.int64)
    part_p = np.asarray(part_tbl.column("person_id").to_numpy(zero_copy_only=False), dtype=np.int64)
    if pop_r.size != part_r.size:
        raise DataError(
            message(
                "The partition does not belong to this data.",
                "Partition row count differs from data.population.",
                "Create the base partition on this PredictionData.",
                {"partition": int(part_r.size), "population": int(pop_r.size)},
            )
        )
    if np.array_equal(pop_r, part_r):
        if not np.array_equal(pop_p, part_p):
            raise DataError(
                message(
                    "The partition does not belong to this data.",
                    "Person ids differ from data.population.",
                    "Create the base partition on this PredictionData.",
                    "person_id mismatch",
                )
            )
        base_fold = base._fold
        y_aligned = pop_y
    else:
        o_pop = np.argsort(pop_r, kind="mergesort")
        o_part = np.argsort(part_r, kind="mergesort")
        if not (
            np.array_equal(pop_r[o_pop], part_r[o_part])
            and np.array_equal(pop_p[o_pop], part_p[o_part])
        ):
            raise DataError(
                message(
                    "The partition does not belong to this data.",
                    "Its rows and people differ from data.population.",
                    "Create the base partition on this PredictionData.",
                    "row/person mismatch",
                )
            )
        # Align pop_y to base._row_id order (base._row_id is sorted ascending!)
        y_aligned = pop_y[o_pop]
        base_fold = base._fold

    # Count outcomes strictly over base.train rows ONLY (safe under temporal + gap_days!)
    train_mask = base_fold >= 0
    if not bool(np.any(train_mask)):
        raise DataError(
            message(
                "The base partition has no training rows.",
                "Cannot subsample an empty training set.",
                "Use a base partition with non-empty train.",
                0,
            )
        )
    train_p_rows = part_p[train_mask]
    train_y_rows = y_aligned[train_mask]
    train_persons, inv = np.unique(train_p_rows, return_inverse=True)
    person_outcomes = np.bincount(inv, weights=train_y_rows, minlength=train_persons.size).astype(
        np.int64
    )
    e_train = int(person_outcomes.sum())
    pos_idx = np.flatnonzero(person_outcomes > 0)
    neg_idx = np.flatnonzero(person_outcomes == 0)

    if pos_idx.size < folds:
        raise DataError(
            message(
                f"Base training set has fewer outcome-positive persons ({pos_idx.size}) "
                f"than folds ({folds}).",
                "Each fold requires at least one outcome-positive person.",
                "Use fewer folds or more data.",
                {"pos_persons": int(pos_idx.size), "folds": folds},
            )
        )

    if stratify:
        rng_pos = np.random.default_rng(derive_seed(ordering_seed, "subsample_train.pos"))
        rng_neg = np.random.default_rng(derive_seed(ordering_seed, "subsample_train.neg"))
        pos_perm = rng_pos.permutation(pos_idx)
        neg_perm = rng_neg.permutation(neg_idx)
        if max_outcomes is not None:
            if e_train <= max_outcomes:
                sel_pos = pos_perm
                sel_neg = neg_perm
            else:
                cum_out = np.cumsum(person_outcomes[pos_perm])
                stop = int(np.searchsorted(cum_out, max_outcomes, side="left")) + 1
                sel_pos = pos_perm[: min(stop, pos_perm.size)]
                k_actual = int(person_outcomes[sel_pos].sum())
                n_neg_keep = min(neg_perm.size, round(neg_perm.size * k_actual / e_train))
                sel_neg = neg_perm[:n_neg_keep]
        else:
            assert max_persons is not None
            if train_persons.size <= max_persons:
                sel_pos = pos_perm
                sel_neg = neg_perm
            else:
                n_pos_keep = min(
                    pos_perm.size,
                    max(folds, round(max_persons * pos_perm.size / train_persons.size)),
                )
                n_neg_keep = min(neg_perm.size, max(0, max_persons - n_pos_keep))
                sel_pos = pos_perm[:n_pos_keep]
                sel_neg = neg_perm[:n_neg_keep]
    else:
        rng_all = np.random.default_rng(derive_seed(ordering_seed, "subsample_train.all"))
        all_perm = rng_all.permutation(train_persons.size)
        if max_outcomes is not None:
            if e_train <= max_outcomes:
                chosen_idx = all_perm
            else:
                cum_out = np.cumsum(person_outcomes[all_perm])
                stop = int(np.searchsorted(cum_out, max_outcomes, side="left")) + 1
                chosen_idx = all_perm[: min(stop, all_perm.size)]
        else:
            assert max_persons is not None
            chosen_idx = all_perm[: min(max_persons, all_perm.size)]
        sel_pos = chosen_idx[person_outcomes[chosen_idx] > 0]
        sel_neg = chosen_idx[person_outcomes[chosen_idx] == 0]

    if sel_pos.size < folds:
        raise DataError(
            message(
                f"Subsampled training set has only {sel_pos.size} outcome-positive persons "
                f"for {folds} folds.",
                "Every cross-validation fold needs at least one outcome-positive person.",
                "Increase the budget or reduce folds.",
                {"selected_pos_persons": int(sel_pos.size), "folds": folds},
            )
        )

    # Stratified round-robin fold assignment on selected training persons
    rng_fold = np.random.default_rng(derive_seed(fold_seed, "subsample_train.folds"))
    p_fold = np.full(train_persons.size, _UNUSED, dtype=np.int64)
    pos_shuffled = rng_fold.permutation(sel_pos)
    neg_shuffled = rng_fold.permutation(sel_neg)
    p_fold[pos_shuffled] = np.arange(pos_shuffled.size, dtype=np.int64) % folds
    p_fold[neg_shuffled] = (
        np.arange(neg_shuffled.size, dtype=np.int64) + pos_shuffled.size
    ) % folds

    new_fold = base_fold.copy()
    new_fold[train_mask] = p_fold[inv]
    labels = np.array([f"fold_{i}" for i in range(folds)] + ["unused", "test"], dtype=object)
    code = np.where(new_fold == _UNUSED, folds, np.where(new_fold == _TEST, folds + 1, new_fold))
    return Partition._create(
        pa.table(
            {
                "row_id": pa.array(part_r, pa.int64()),
                "person_id": pa.array(part_p, pa.int64()),
                "part": pa.array(labels[code], pa.string()),
            }
        )
    )


def split(data: PredictionData, split: Split | None = None, *, seed: int = 0) -> Partition:
    """Divide a population into a test set and folds, by person.

    Args:
        data: The population to divide.
        split: How to divide it. Defaults to ``Split()``: 25% test, three folds, random,
            stratified by outcome.
        seed: Seed for the assignment. The same data, split and seed give the same
            result.

    Returns:
        The assignment of every cohort entry.

    Raises:
        DataError: If a fold would contain no outcomes.

    Example:
        >>> import prognos as pg
        >>> partition = pg.split(data, split=pg.Split(test_fraction=0.2), seed=1)  # doctest: +SKIP
    """
    from prognos._data import PredictionData as Data

    expect(data, Data, function="split", argument="data")
    if split is not None:
        expect(split, Split, function="split", argument="split")
    expect_count(seed, function="split", argument="seed", minimum=0)
    tar = data.problem.time_at_risk
    return _partition(data.population, split or Split(), seed=seed, tar_end=tar.end)


def _partition(population: pa.Table, split: Split, *, seed: int, tar_end: int) -> Partition:
    """Assign every entry of a population table to a part.

    Args:
        population: Columns ``row_id``, ``person_id``, ``index_date`` (date32 or whole
            days) and ``outcome``.
        split: How to divide it.
        seed: The run's seed.
        tar_end: The last day of the time-at-risk; the default gap for ``"temporal"``.
    """
    if split.fixed_test or split.max_training_persons is not None:
        base_split = dataclasses.replace(
            split,
            max_training_outcomes=None,
            max_training_persons=None,
            fixed_test=False,
            training_ordering_seed=None,
            training_stratify=True,
        )
        base = _partition(population, base_split, seed=seed, tar_end=tar_end)
        if split.max_training_outcomes is None and split.max_training_persons is None:
            return base
        ord_seed = seed if split.training_ordering_seed is None else split.training_ordering_seed
        budget = (
            split.max_training_outcomes
            if split.max_training_outcomes is not None
            else split.max_training_persons
        )
        fold_seed = derive_seed(ord_seed, f"budget_{budget}")
        return _subsample_partition(
            base,
            population,
            max_outcomes=split.max_training_outcomes,
            max_persons=split.max_training_persons,
            stratify=split.training_stratify,
            folds=split.folds,
            ordering_seed=ord_seed,
            fold_seed=fold_seed,
        )

    import pyarrow as pa
    import pyarrow.compute as pc

    row_id = np.asarray(population.column("row_id").to_numpy(zero_copy_only=False), np.int64)
    person = np.asarray(population.column("person_id").to_numpy(zero_copy_only=False), np.int64)
    outcome = np.asarray(population.column("outcome").to_numpy(zero_copy_only=False), np.bool_)
    if person.size <= 1 or bool(np.all(person[1:] > person[:-1])):
        persons = person
        inverse = np.arange(person.size, dtype=np.intp)
        n_persons = persons.size
        has_outcome = outcome
    elif bool(np.all(person[1:] >= person[:-1])):
        new_p = np.empty(person.size, dtype=np.bool_)
        new_p[0] = True
        np.not_equal(person[1:], person[:-1], out=new_p[1:])
        persons = person[new_p]
        inverse = np.empty(person.size, dtype=np.intp)
        inverse[0] = 0
        np.cumsum(new_p[1:], out=inverse[1:])
        n_persons = persons.size
        has_outcome = np.bincount(inverse, weights=outcome, minlength=n_persons) > 0
    else:
        persons, inverse = np.unique(person, return_inverse=True)
        n_persons = persons.size
        has_outcome = np.bincount(inverse, weights=outcome, minlength=n_persons) > 0
    step_seed = derive_seed(seed, "split")
    unused = np.zeros(row_id.size, dtype=np.bool_)
    tf, k = float(split.test_fraction), split.folds

    # Per person: _TEST, _UNUSED, or 0..k-1 for fold k.
    max_train_out = split.max_training_outcomes
    if split.outer_folds is not None:
        assert split.outer_fold is not None
        outer_seed = derive_seed(seed, "split.nested_outer")
        all_eligible = np.ones(n_persons, np.bool_)
        if split.stratify:
            outer_assign = _stratified(
                has_outcome,
                all_eligible,
                0.0,
                split.outer_folds,
                np.random.default_rng(outer_seed),
            )
        else:
            u_outer = hash_uniform(persons, outer_seed)
            outer_assign = np.minimum(
                (u_outer * split.outer_folds).astype(np.int64), split.outer_folds - 1
            )
        eligible = outer_assign != split.outer_fold
        if not bool(np.any(~eligible)):
            raise DataError(
                message(
                    f"Outer fold {split.outer_fold} would contain no entries.",
                    "There are too few people to distribute across the requested outer_folds.",
                    "Use fewer outer_folds or a larger population.",
                    f"{safe_log_count(n_persons)} persons over {split.outer_folds} outer folds",
                )
            )
        inner_seed = derive_seed(seed, f"split.nested_inner_{split.outer_fold}")
        if split.stratify:
            fold = _stratified(has_outcome, eligible, 0.0, k, np.random.default_rng(inner_seed))
        else:
            u_inner = hash_uniform(persons, inner_seed)
            fold = np.where(eligible, np.minimum((u_inner * k).astype(np.int64), k - 1), _TEST)
    elif split.method == "random":
        eligible = np.ones(n_persons, np.bool_)
        total_outcomes = int(np.count_nonzero(outcome))
        if max_train_out is not None and total_outcomes * (1.0 - tf) > max_train_out:
            person_outcomes = np.bincount(inverse, weights=outcome, minlength=n_persons).astype(
                np.int64
            )
            train_pos, train_neg = sample_persons_outcome_aware(
                persons,
                person_outcomes,
                max_train_out,
                derive_seed(seed, "split.outcome_limited"),
                require_remaining_outcome=(tf > 0.0),
            )
            fold = np.full(n_persons, _TEST if tf > 0.0 else _UNUSED, dtype=np.int64)
            rng = np.random.default_rng(step_seed)
            pos_perm = rng.permutation(train_pos)
            neg_perm = rng.permutation(train_neg)
            fold[pos_perm] = np.arange(pos_perm.size) % k
            fold[neg_perm] = (np.arange(neg_perm.size) + pos_perm.size) % k
            n_sel_entries = int(train_pos.size + train_neg.size)
            n_sel_outcomes = int(person_outcomes[train_pos].sum())
            logger.info(
                "Outcome-limited split selected %s outcome entries (%s/%s persons) for training",
                safe_outcome_count(n_sel_entries, n_sel_outcomes),
                safe_log_count(n_sel_entries),
                safe_log_count(n_persons),
            )
        else:
            if max_train_out is not None:
                logger.info(
                    "Outcome-limited split did not trigger (%s total outcomes with "
                    "test_fraction=%g already fits within max_training_outcomes=%d); "
                    "using standard stratified split",
                    safe_outcome_count(row_id.size, total_outcomes),
                    tf,
                    max_train_out,
                )
            if split.stratify:
                fold = _stratified(has_outcome, eligible, tf, k, np.random.default_rng(step_seed))
            else:
                u = hash_uniform(persons, step_seed)
                in_train = np.minimum(((u - tf) / (1 - tf) * k).astype(np.int64), k - 1)
                fold = np.where(u < tf, _TEST, in_train)
    else:
        days = population.column("index_date")
        if days.null_count:
            raise DataError(
                message(
                    "Temporal splitting requires non-null index dates for every cohort entry.",
                    "People cannot be ordered chronologically without index_date values.",
                    "Use Split(method='random'), or supply index_date values in the population.",
                    f"{safe_log_count(days.null_count)} missing index dates",
                )
            )
        if not pa.types.is_integer(days.type):
            days = pc.cast(pc.cast(days, pa.date32(), safe=False), pa.int32())
        day = np.asarray(days.to_numpy(zero_copy_only=False), np.int64)
        latest = np.full(n_persons, np.iinfo(np.int64).min, dtype=np.int64)
        np.maximum.at(latest, inverse, day)
        if split.split_date is not None:
            cutoff_date = (
                split.split_date
                if isinstance(split.split_date, _dt.date)
                else _dt.date.fromisoformat(split.split_date)
            )
            cutoff = (cutoff_date - _dt.date(1970, 1, 1)).days
            eligible = latest < cutoff
            if bool(np.all(eligible)):
                raise DataError(
                    message(
                        f"Temporal split_date={split.split_date!r} leaves no entries in the "
                        "test set.",
                        "No person has an index date on or after split_date.",
                        "Choose an earlier split_date inside the cohort's date range.",
                        str(split.split_date),
                    )
                )
            if not bool(np.any(eligible)):
                raise DataError(
                    message(
                        f"Temporal split_date={split.split_date!r} leaves no entries for training.",
                        "Every person has an index date on or after split_date.",
                        "Choose a later split_date inside the cohort's date range.",
                        str(split.split_date),
                    )
                )
            gap = tar_end if split.gap_days is None else split.gap_days
            in_test = ~eligible[inverse]
            unused = (~in_test & (day + gap >= cutoff)) | (in_test & (day < cutoff))
        else:
            n_test = int(np.floor(tf * n_persons + 0.5))
            by_date = np.lexsort((persons, latest))
            eligible = np.ones(n_persons, np.bool_)
            eligible[by_date[n_persons - n_test :]] = False
            if n_test:
                # The split date is the earliest latest index date among the test people.
                cutoff = int(np.min(latest[~eligible]))
                gap = tar_end if split.gap_days is None else split.gap_days
                in_test = ~eligible[inverse]
                # Training entries whose time-at-risk reaches the split date, and test people's
                # entries before it, are left out; the test set holds only entries from it on.
                unused = (~in_test & (day + gap >= cutoff)) | (in_test & (day < cutoff))
        elig_row = ~unused & eligible[inverse]
        elig_person_entries = np.bincount(inverse[elig_row], minlength=n_persons)
        if bool(np.any(eligible)) and int(elig_person_entries.sum()) == 0:
            gap_used = tar_end if split.gap_days is None else split.gap_days
            raise DataError(
                message(
                    "The temporal split leaves no training entries (and no outcomes) after "
                    "applying gap_days.",
                    f"Every pre-cutoff entry falls within the {gap_used}-day temporal leakage "
                    "gap before the test period.",
                    "Choose a later split_date, a smaller test_fraction, or an explicit smaller "
                    "gap_days.",
                    {"split_date": split.split_date, "gap_days": gap_used},
                )
            )
        elig_person_outcomes = np.bincount(
            inverse[elig_row], weights=outcome[elig_row], minlength=n_persons
        ).astype(np.int64)
        elig_total_outcomes = int(elig_person_outcomes.sum())
        if max_train_out is not None and elig_total_outcomes > max_train_out:
            elig_persons = np.flatnonzero(elig_person_entries > 0)
            sub_pos, sub_neg = sample_persons_outcome_aware(
                persons[elig_persons],
                elig_person_outcomes[elig_persons],
                max_train_out,
                derive_seed(seed, "split.outcome_limited"),
                require_remaining_outcome=False,
            )
            train_pos = elig_persons[sub_pos]
            train_neg = elig_persons[sub_neg]
            fold = np.where(eligible, _UNUSED, _TEST)
            rng = np.random.default_rng(step_seed)
            pos_perm = rng.permutation(train_pos)
            neg_perm = rng.permutation(train_neg)
            fold[pos_perm] = np.arange(pos_perm.size) % k
            fold[neg_perm] = (np.arange(neg_perm.size) + pos_perm.size) % k
            n_sel_elig = int(train_pos.size + train_neg.size)
            n_sel_elig_outcomes = int(elig_person_outcomes[train_pos].sum())
            logger.info(
                "Outcome-limited temporal split selected %s pre-cutoff outcome entries "
                "(%s/%s eligible persons) for training",
                safe_outcome_count(n_sel_elig, n_sel_elig_outcomes),
                safe_log_count(n_sel_elig),
                safe_log_count(int(elig_persons.size)),
            )
        elif split.stratify:
            train_mask = eligible & (elig_person_entries > 0)
            fold = _stratified(
                elig_person_outcomes > 0, train_mask, 0.0, k, np.random.default_rng(step_seed)
            )
            fold = np.where(~eligible, _TEST, np.where(train_mask, fold, _UNUSED))
        else:
            u = hash_uniform(persons, step_seed)
            fold = np.where(eligible, np.minimum((u * k).astype(np.int64), k - 1), _TEST)

    entry_fold = fold[inverse]
    unused = unused | (entry_fold == _UNUSED)
    for index in range(k):
        if not bool(np.any(outcome[(entry_fold == index) & ~unused])):
            n_train = int(np.count_nonzero(~unused & (entry_fold >= 0)))
            n_outcomes = int(np.count_nonzero(outcome & ~unused & (entry_fold >= 0)))
            raise DataError(
                message(
                    f"Fold {index} would contain no outcomes.",
                    "A fold without outcomes cannot be used to fit or evaluate a model.",
                    "Use fewer folds, a smaller test set, or a larger population.",
                    f"{safe_outcome_count(n_train, n_outcomes)} outcomes in the training set "
                    f"over {k} folds",
                )
            )
    labels = np.array([f"fold_{i}" for i in range(k)] + ["unused", "test"], dtype=object)
    code = np.where(unused, k, np.where(entry_fold < 0, k + 1, entry_fold))
    return Partition._create(
        pa.table(
            {
                "row_id": pa.array(row_id, pa.int64()),
                "person_id": pa.array(person, pa.int64()),
                "part": pa.array(labels[code], pa.string()),
            }
        )
    )


def _stratified(
    has_outcome: NDArray[np.bool_],
    eligible: NDArray[np.bool_],
    test_fraction: float,
    folds: int,
    rng: np.random.Generator,
) -> NDArray[np.int64]:
    """Assign eligible people to the test set or a fold, per outcome group.

    People who are not eligible go to the test set. Within each outcome group the same
    share goes to the test set, and the rest are dealt to the folds in turn after
    shuffling, so every part has the same share of people with the outcome.
    """
    fold = np.full(has_outcome.size, _TEST, dtype=np.int64)
    dealt = 0
    for group in (has_outcome & eligible, ~has_outcome & eligible):
        members = rng.permutation(np.flatnonzero(group))
        n_test = int(np.floor(test_fraction * members.size + 0.5))
        rest = members[n_test:]
        fold[rest] = (np.arange(rest.size) + dealt) % folds
        dealt += rest.size
    return fold
