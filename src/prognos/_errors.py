"""Exceptions raised by prognos.

Every message has the same four parts, in this order: what went wrong, why, how to fix
it, and the offending value. Nothing in prognos swallows an exception and carries on.
"""

from __future__ import annotations

import datetime as _dt
import math
import os
import re
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import NoReturn

__all__ = [
    "CohortError",
    "DataError",
    "DatabaseError",
    "MissingDependencyError",
    "PrognosError",
    "SpecError",
]


class PrognosError(Exception):
    """Base class of every exception that prognos raises on purpose."""


def message(what: str, why: str, fix: str, got: object) -> str:
    """Build an error message with the four parts every prognos error has.

    Args:
        what: What went wrong, as a sentence.
        why: Why it is a problem, as a sentence.
        fix: How to fix it, as a sentence.
        got: The offending value. Never a patient-level value.

    Returns:
        The four parts as one line, ending with ``Got <value>.``

    Example:
        >>> message("The end is before the start.", "A window needs a day.", "Swap them.", (5, 1))
        'The end is before the start. A window needs a day. Swap them. Got (5, 1).'
    """
    return f"{what} {why} {fix} Got {got!r}."


class SpecError(PrognosError, ValueError):
    """A specification is invalid.

    Raised as early as possible: when the specification is constructed if the problem
    can be seen from the specification alone, otherwise before the first database
    query, or when a saved specification is read. Examples: a time-at-risk whose end is
    before its start, a covariate window that ends after the index date, or a covariate
    window that overlaps the time-at-risk.
    """


class DatabaseError(PrognosError):
    """A database could not be reached, or it rejected a statement.

    The message names the dialect, the statement that failed and the database's own
    error text.
    """


class CohortError(PrognosError):
    """A cohort is missing, empty or cannot be generated.

    Example: a cohort id that has no rows in the cohort table.
    """


class DataError(PrognosError):
    """Extracted or supplied data cannot be used.

    Examples: no outcomes left after applying the population rules, a horizon beyond the
    follow-up in the data, or a pre-extracted table with a missing column.
    """


class MissingDependencyError(PrognosError, ImportError):
    """An optional dependency or an extension package is needed and is not installed.

    Raised, for example, when a cohort definition is generated without the
    ``prognos[cohorts]`` extra, or when a saved study names an extension package that
    is not installed. The message gives the exact ``pip install`` command.
    """


def expect(value: object, kind: type | tuple[type, ...], *, function: str, argument: str) -> None:
    """Raise a clear error when a public function is given the wrong kind of object.

    Args:
        value: The value that was passed.
        kind: The type, or types, it must be an instance of.
        function: The function's name, for the message.
        argument: The argument's name, for the message.

    Raises:
        SpecError: If ``value`` is not an instance of ``kind``.
    """
    if isinstance(value, kind):
        return
    kinds = kind if isinstance(kind, tuple) else (kind,)
    wanted = " or ".join(k.__name__ for k in kinds)
    raise SpecError(
        message(
            f"{function} got the wrong kind of value for {argument}.",
            f"It must be {wanted}.",
            f"Check the order of the arguments; see help(prognos.{function}).",
            type(value).__name__,
        )
    )


def expect_count(value: object, *, function: str, argument: str, minimum: int = 1) -> None:
    """Raise a clear error when an argument is not a whole number of at least ``minimum``.

    Raises:
        SpecError: If ``value`` is not an ``int`` (a ``bool`` does not count) or is too small.
    """
    if isinstance(value, int) and not isinstance(value, bool) and value >= minimum:
        return
    raise SpecError(
        message(
            f"{function} got an invalid {argument}.",
            f"It must be a whole number of at least {minimum}.",
            f"Pass a whole number such as {max(minimum, 1)}.",
            value,
        )
    )


# --- Checks of specification fields -------------------------------------------------------
# One home for the checks that specifications run when they are built (``Problem``,
# covariate analyses, estimators, ``Tuning``). Each raises a ``SpecError`` that names the
# class and the field.


def expect_path(value: object, *, function: str, argument: str = "path") -> Path:
    """Validate that ``value`` is a non-empty filesystem path and return it as a `Path`."""
    if not isinstance(value, (str, os.PathLike)):
        raise SpecError(
            message(
                f"{function} expected a path for {argument}, got {type(value).__name__}.",
                "File and directory locations must be strings or pathlib.Path objects.",
                f"Pass a string or Path for {argument}.",
                type(value).__name__,
            )
        )
    text = os.fspath(value)
    if not isinstance(text, str) or not text.strip():
        raise SpecError(
            message(
                f"{function} got an empty or non-text path for {argument}.",
                "A filesystem location must be a non-empty string path.",
                f"Pass a non-empty string or pathlib.Path for {argument}.",
                value,
            )
        )
    return Path(text)


def fail_field(owner: str, field_name: str, rule: str, why: str, fix: str, got: object) -> NoReturn:
    """Raise a ``SpecError`` for one field of a specification.

    Args:
        owner: The class name, such as ``"Problem"``.
        field_name: The field, such as ``"min_prior_observation"``.
        rule: What the field must be, completing ``"<owner>.<field> ..."``.
        why: Why, as a sentence.
        fix: How to fix it, as a sentence.
        got: The offending value.

    Raises:
        SpecError: Always.
    """
    raise SpecError(message(f"{owner}.{field_name} {rule}.", why, fix, got))


def is_int(value: object) -> bool:
    """Return whether ``value`` is a whole number; a ``bool`` is not one."""
    return isinstance(value, int) and not isinstance(value, bool)


def is_number(value: object) -> bool:
    """Return whether ``value`` is a finite int or float; a ``bool`` is not one."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def check_int(owner: str, field_name: str, value: object, *, minimum: int | None = None) -> None:
    """Check that a field is a whole number, at least ``minimum`` when one is given."""
    if not is_int(value):
        fail_field(
            owner,
            field_name,
            "must be a whole number",
            "Days, counts and sizes are whole numbers.",
            "Pass an int.",
            value,
        )
    assert isinstance(value, int)
    if minimum is not None and value < minimum:
        fail_field(
            owner,
            field_name,
            f"must be at least {minimum}",
            "Smaller values have no meaning here.",
            f"Pass a value of {minimum} or more.",
            value,
        )


def check_bool(owner: str, field_name: str, value: object) -> None:
    """Check that a field is True or False."""
    if not isinstance(value, bool):
        fail_field(
            owner,
            field_name,
            "must be True or False",
            "It switches a rule on or off.",
            "Pass a bool.",
            value,
        )


def check_choice(owner: str, field_name: str, value: object, allowed: Collection[str]) -> None:
    """Check that a field is one of the allowed text values."""
    if not isinstance(value, str) or value not in allowed:
        options = ", ".join(repr(option) for option in allowed)
        fail_field(
            owner,
            field_name,
            f"must be one of {options}",
            "Other values are not defined.",
            "Pass one of the listed values.",
            value,
        )


def check_optional_text(owner: str, field_name: str, value: object) -> None:
    """Check that a field is text or None."""
    if value is not None and not isinstance(value, str):
        fail_field(
            owner, field_name, "must be text or None", "It is a label.", "Pass a str.", value
        )


_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def check_optional_date(owner: str, field_name: str, value: object) -> str | None:
    """Validate an optional calendar date and return canonical ISO ``'YYYY-MM-DD'`` text.

    Accepts ``None``, a ``datetime.date`` (not ``datetime.datetime``), or an ISO
    ``'YYYY-MM-DD'`` string.
    """
    if value is None:
        return None
    if isinstance(value, _dt.datetime):
        fail_field(
            owner,
            field_name,
            "must be a calendar date ('YYYY-MM-DD' or datetime.date), not datetime",
            "Cohort index dates are calendar dates without a time of day.",
            "Pass a date such as '2020-01-01' or datetime.date(2020, 1, 1).",
            value,
        )
    if isinstance(value, _dt.date):
        return value.isoformat()
    if isinstance(value, str):
        text = value.strip()
        if _ISO_DATE.fullmatch(text):
            try:
                return _dt.date.fromisoformat(text).isoformat()
            except ValueError:
                pass
    fail_field(
        owner,
        field_name,
        "must be an ISO date ('YYYY-MM-DD'), datetime.date, or None",
        "Calendar bounds are matched against OMOP cohort_start_date values.",
        "Pass a date such as '2020-01-01' or datetime.date(2020, 1, 1).",
        value,
    )


def check_sequence(
    owner: str,
    field_name: str,
    value: object,
    *,
    empty: bool = False,
    rule: str = "must be a list",
    why: str = "It holds several values.",
    fix: str = "Pass a list or tuple.",
) -> tuple[object, ...]:
    """Return a sequence field as a tuple, rejecting text and, unless allowed, emptiness."""
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        fail_field(owner, field_name, rule, why, fix, value)
    values = tuple(value)
    if not values and not empty:
        fail_field(
            owner,
            field_name,
            "must not be empty",
            "Nothing would be used.",
            "Give at least one value.",
            values,
        )
    return values


# --- Format versions of saved directories ------------------------------------------------

_FORMAT = re.compile(r"prognos\.([a-z_]+)/(\d+)\.(\d+)")


def check_format(
    document: object,
    *,
    kind: str,
    version: tuple[int, int],
    path: object,
    field: str = "schema",
) -> None:
    """Check the ``"schema"`` (or ``field``) of a saved directory's JSON file before reading.

    A saved directory declares ``"prognos.<kind>/<major>.<minor>"``. Files of the
    current major version and of the same or an earlier minor version are read; a file
    of another kind, another major version or a newer minor version is refused.

    Args:
        document: The parsed JSON file.
        kind: The kind of directory, such as ``"model"`` or ``"prediction_data"``.
        version: The (major, minor) version this prognos writes.
        path: The directory, for the message.
        field: The JSON key holding the format tag (default ``"schema"``).

    Raises:
        DataError: If the file is not of this kind or of a version this prognos reads.
    """
    major, minor = version
    schema = document.get(field) if isinstance(document, dict) else None
    match = (
        re.fullmatch(r"prognos\.([a-z_]+)/(\d+)\.(\d+)", schema)
        if isinstance(schema, str)
        else None
    )
    if (
        field == "schema"
        and schema == f"prognos.{kind}"
        and isinstance(document, dict)
        and "schema_version" in document
    ):
        # Before milestone 2 the version was a separate number, "schema_version".
        raise DataError(
            message(
                f"The {kind.replace('_', ' ')} was saved in an old format of prognos, "
                "which this version cannot read.",
                "It was written by a development version from before the format name "
                f"carried its version (schema_version {document.get('schema_version')!r}); "
                f"this version reads 'prognos.{kind}/{major}.0' to "
                f"'prognos.{kind}/{major}.{minor}'.",
                "Make it again with this version of prognos: extract the data again, or "
                "develop the model again.",
                f"{path}: {schema!r}",
            )
        )
    if match is None or match.group(1) != kind:
        raise DataError(
            message(
                f"The directory is not a saved prognos {kind.replace('_', ' ')}.",
                f"Its JSON file does not declare {field} 'prognos.{kind}/<major>.<minor>'.",
                f"Pass a directory that prognos wrote for a {kind.replace('_', ' ')}.",
                f"{path}: {schema!r}",
            )
        )
    found_major, found_minor = int(match.group(2)), int(match.group(3))
    if found_major != major or found_minor > minor:
        raise DataError(
            message(
                f"The {kind.replace('_', ' ')} was saved in format {found_major}.{found_minor}, "
                "which this version of prognos cannot read.",
                f"This version reads formats {major}.0 to {major}.{minor}.",
                "Read it with the version of prognos that saved it, or a newer one, or save "
                "it again with this version.",
                f"{path}: {schema!r}",
            )
        )
