"""JSON encoding of specifications, the registry of type names, and specification hashes.

Every specification is a frozen dataclass and is encoded generically from its fields as
``{"type": "<registered name>", ...fields}``.
Built-in classes are known by their class name and are found lazily in the modules that
define them, so this module imports none of them. Extensions are known by the name given
to `prognos.extend.register`.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import importlib
import inspect
import json
import math
import re
from collections.abc import Mapping
from typing import Any, TypeVar

from prognos._errors import MissingDependencyError, SpecError, message

__all__ = [
    "SCHEMA_VERSION",
    "decode",
    "encode",
    "from_json",
    "register",
    "spec_hash",
    "to_json",
    "type_name",
]

T = TypeVar("T")

SCHEMA_VERSION = (1, 0)
"""The major and minor version of the specification files this version writes."""

_BUILTIN_MODULES = (
    "prognos._problem",
    "prognos.covariates",
    "prognos.models",
    "prognos._tuning",
    "prognos.preprocessing",
    "prognos._split",
    "prognos._analysis",
    "prognos._provenance",
)
"""The modules whose public dataclasses are built-in specifications."""

_HASH_IGNORED = frozenset({"name", "description"})

_extensions: dict[str, type] = {}
_extension_names: dict[type, str] = {}
_builtins: dict[str, type] | None = None

_SCHEMA = re.compile(r"^prognos\.([a-z_]+)/(\d+)\.(\d+)$")


def _in_builtin_module(module: str, target: str) -> bool:
    """Return whether ``module`` is ``target`` or a submodule within package ``target``."""
    return module == target or module.startswith(f"{target}.")


def _builtin_types() -> dict[str, type]:
    """Return the built-in specification classes by name, importing their modules once."""
    global _builtins
    if _builtins is None:
        found: dict[str, type] = {}
        for module_name in _BUILTIN_MODULES:
            module = importlib.import_module(module_name)
            for attribute in vars(module).values():
                if (
                    isinstance(attribute, type)
                    and dataclasses.is_dataclass(attribute)
                    and _in_builtin_module(attribute.__module__, module_name)
                    and not attribute.__name__.startswith("_")
                ):
                    found[attribute.__name__] = attribute
        _builtins = found
    return _builtins


def _is_builtin(cls: type) -> bool:
    return (
        any(_in_builtin_module(cls.__module__, module) for module in _BUILTIN_MODULES)
        and not cls.__name__.startswith("_")
        and _builtin_types().get(cls.__name__) is cls
    )


def register(name: str, cls: type) -> None:
    """Record ``cls`` under the stable ``name``; see `prognos.extend.register`.

    Args:
        name: A name of the form ``"package.Thing"``.
        cls: The class to record.

    Raises:
        SpecError: If the name is malformed or already taken by another class, or the
            class already has another name.
    """
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][\w]*(\.[A-Za-z_][\w]*)+", name):
        raise SpecError(
            message(
                "An extension name must have the form 'package.Thing'.",
                "Names without a package part are reserved for prognos' own types.",
                "Prefix the name with the name of your package, such as 'mylab.MyModel'.",
                name,
            )
        )
    if not isinstance(cls, type):
        raise SpecError(
            message(
                f"register({name!r}) was applied to something that is not a class.",
                "Only classes can be saved and loaded by name.",
                "Put the decorator directly above the class definition.",
                cls,
            )
        )
    taken = _extensions.get(name)
    if taken is not None and taken is not cls:
        raise SpecError(
            message(
                f"The extension name {name!r} is already registered for another class.",
                "A saved file must name exactly one class.",
                "Choose a different name, or remove the other registration.",
                f"{taken.__module__}.{taken.__qualname__}",
            )
        )
    other = _extension_names.get(cls)
    if other is not None and other != name:
        raise SpecError(
            message(
                f"The class {cls.__qualname__} is already registered as {other!r}.",
                "A class can have only one stable name.",
                "Register it once.",
                name,
            )
        )
    _extensions[name] = cls
    _extension_names[cls] = name


def type_name(cls: type) -> str:
    """Return the name a specification class is saved under.

    Args:
        cls: A built-in specification class or a registered extension class.

    Returns:
        The class name for a built-in class, or the registered name of an extension.

    Raises:
        SpecError: If the class is neither built in nor registered.
    """
    name = _extension_names.get(cls)
    if name is not None:
        return name
    if _is_builtin(cls):
        return cls.__name__
    raise SpecError(
        message(
            f"The class {cls.__module__}.{cls.__qualname__} has no registered name.",
            "Only built-in classes and registered extensions can be saved and loaded.",
            "Decorate the class with @prognos.extend.register('package.Thing').",
            cls.__qualname__,
        )
    )


def _lookup(name: str) -> type:
    cls = _extensions.get(name)
    if cls is None:
        cls = _builtin_types().get(name)
    if cls is None:
        package = name.split(".", 1)[0]
        raise MissingDependencyError(
            message(
                f"The type {name!r} is not known to this installation.",
                "It is neither a built-in prognos type nor registered by an installed extension.",
                f"Install the package that defines it (for example: pip install {package}) "
                "and import it before loading.",
                name,
            )
        )
    return cls


def _is_cohort(cls: type) -> bool:
    return cls.__name__ == "Cohort" and cls.__module__ == "prognos._problem"


def _is_metric_class(cls: type) -> bool:
    return any(
        base.__name__ == "Metric" and base.__module__ == "prognos.extend" for base in cls.__mro__
    )


def _is_sklearn_classifier(cls: type) -> bool:
    return cls.__name__ == "SklearnClassifier" and cls.__module__ == "prognos.models"


def _mangled_slot_name(base: type, slot: str) -> str:
    """Return the runtime attribute name for ``slot`` declared on ``base``."""
    prefix = base.__name__.lstrip("_")
    if prefix and slot.startswith("__") and not slot.endswith("__"):
        return f"_{prefix}{slot}"
    return slot


def _instance_state(obj: object) -> dict[str, object]:
    """Return instance ``__dict__`` and populated ``__slots__`` (including name-mangled)."""
    state: dict[str, object] = {}
    inst_dict = getattr(obj, "__dict__", None)
    if isinstance(inst_dict, Mapping):
        state.update(inst_dict)
    for base in type(obj).__mro__:
        slots = base.__dict__.get("__slots__", ())
        slot_names = (slots,) if isinstance(slots, str) else slots
        for slot in slot_names:
            if slot in ("__dict__", "__weakref__"):
                continue
            attr = _mangled_slot_name(base, slot)
            if hasattr(obj, attr):
                state[attr] = getattr(obj, attr)
    return state


def _check_stateless_metric(obj: object) -> None:
    """Refuse encoding/hashing a non-dataclass ``Metric`` that holds state or needs init args."""
    cls = type(obj)
    state = _instance_state(obj)
    requires_args = False
    try:
        sig = inspect.signature(cls)
    except (TypeError, ValueError):
        sig = None
    if sig is not None:
        requires_args = any(
            param.default is inspect.Parameter.empty
            and param.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
            for param in sig.parameters.values()
        )
    if state or requires_args:
        raise SpecError(
            message(
                f"The Metric {cls.__name__} holds parameters or state without being a dataclass.",
                "A non-dataclass Metric is saved only by its type name, so instance parameters "
                "would be lost on save/load and ignored in spec_hash.",
                "Decorate parameterized Metric subclasses with "
                "@dataclass(frozen=True, slots=True, kw_only=True).",
                obj,
            )
        )


def _hash_sklearn_value(value: object, *, seen: set[int]) -> object:
    """Turn a scikit-learn parameter or nested estimator into canonical JSON values."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else {"__float__": repr(value)}
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"__bytes__": hashlib.sha256(bytes(value)).hexdigest()}
    if isinstance(value, type):
        return {"__type__": f"{value.__module__}.{value.__qualname__}"}
    cls = type(value)
    cls_tag = f"{cls.__module__}.{cls.__qualname__}"
    # NumPy RandomState / Generator: hash internal state instead of memory-address repr().
    if cls_tag == "numpy.random.mtrand.RandomState":
        get_state = getattr(value, "get_state", None)
        if callable(get_state):
            return {"__random_state__": _hash_sklearn_value(get_state(), seen=seen)}
    bit_gen = getattr(value, "bit_generator", None)
    if bit_gen is not None and hasattr(bit_gen, "state"):
        return {"__generator__": _hash_sklearn_value(bit_gen.state, seen=seen)}
    get_params = getattr(value, "get_params", None)
    if callable(get_params) and not isinstance(value, type):
        obj_id = id(value)
        if obj_id in seen:
            return {"__cycle__": cls_tag}
        seen.add(obj_id)
        try:
            return {
                "__sklearn_class__": cls_tag,
                "params": _hash_sklearn_value(get_params(deep=True), seen=seen),
            }
        finally:
            seen.remove(obj_id)
    if isinstance(value, Mapping):
        return {
            str(k): _hash_sklearn_value(v, seen=seen)
            for k, v in sorted(value.items(), key=lambda item: str(item[0]))
        }
    if isinstance(value, (tuple, list)):
        return [_hash_sklearn_value(item, seen=seen) for item in value]
    if isinstance(value, (set, frozenset)):
        encoded = [_hash_sklearn_value(item, seen=seen) for item in value]
        return sorted(encoded, key=lambda item: json.dumps(item, sort_keys=True, allow_nan=False))
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return _hash_sklearn_value(tolist(), seen=seen)
    if isinstance(value, functools.partial):
        obj_id = id(value)
        if obj_id in seen:
            return {"__cycle__": cls_tag}
        seen.add(obj_id)
        try:
            return {
                "__partial__": cls_tag,
                "func": _hash_sklearn_value(value.func, seen=seen),
                "args": _hash_sklearn_value(value.args, seen=seen),
                "keywords": _hash_sklearn_value(value.keywords or {}, seen=seen),
            }
        finally:
            seen.remove(obj_id)
    if callable(value):
        func = getattr(value, "__func__", None)
        bound_self = getattr(value, "__self__", None)
        if func is not None and bound_self is not None:
            return {
                "__method__": f"{func.__module__}.{func.__qualname__}",
                "self": _hash_sklearn_value(bound_self, seen=seen),
            }
        mod = getattr(value, "__module__", None)
        qual = getattr(value, "__qualname__", None) or getattr(value, "__name__", None)
        info: dict[str, object] = {
            "__callable__": f"{mod}.{qual}" if mod and qual else cls_tag,
        }
        code = getattr(value, "__code__", None)
        if code is not None:
            info["code"] = hashlib.sha256(code.co_code).hexdigest()
            info["consts"] = _hash_sklearn_value(code.co_consts, seen=seen)
            info["defaults"] = _hash_sklearn_value(getattr(value, "__defaults__", None), seen=seen)
            info["kwdefaults"] = _hash_sklearn_value(
                getattr(value, "__kwdefaults__", None), seen=seen
            )
            closure = getattr(value, "__closure__", None)
            if closure:
                info["closure"] = [
                    _hash_sklearn_value(cell.cell_contents, seen=seen) for cell in closure
                ]
            return info
        obj_id = id(value)
        if obj_id in seen:
            return {"__cycle__": cls_tag}
        seen.add(obj_id)
        try:
            state = _instance_state(value)
            if state:
                info["state"] = _hash_sklearn_value(state, seen=seen)
            return info
        finally:
            seen.remove(obj_id)
    obj_id = id(value)
    if obj_id in seen:
        return {"__cycle__": cls_tag}
    seen.add(obj_id)
    try:
        state = _instance_state(value)
        if state:
            return {"__opaque__": cls_tag, "state": _hash_sklearn_value(state, seen=seen)}
        return {"__opaque__": cls_tag, "repr": repr(value)}
    finally:
        seen.remove(obj_id)


def _encode_value(value: object, *, for_hash: bool) -> object:
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise SpecError(
                message(
                    "A specification holds a number that is not finite.",
                    "JSON cannot represent NaN or infinity.",
                    "Use a finite number.",
                    value,
                )
            )
        return value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _encode_object(value, for_hash=for_hash)
    if not isinstance(value, type) and _is_metric_class(type(value)):
        _check_stateless_metric(value)
        cls = type(value)
        return {"type": _hash_name(cls) if for_hash else type_name(cls)}
    if isinstance(value, (tuple, list)):
        return [_encode_value(item, for_hash=for_hash) for item in value]
    if isinstance(value, Mapping):
        encoded: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise SpecError(
                    message(
                        "A mapping in a specification has a key that is not text.",
                        "JSON object keys are text.",
                        "Use text keys.",
                        key,
                    )
                )
            if key == "type":
                raise SpecError(
                    message(
                        "A mapping in a specification has the key 'type'.",
                        "That key marks an encoded specification in the JSON.",
                        "Rename the key.",
                        dict(value),
                    )
                )
            encoded[key] = _encode_value(item, for_hash=for_hash)
        return encoded
    raise SpecError(
        message(
            f"A value of type {type(value).__name__} cannot be written as JSON.",
            "Only numbers, text, booleans, lists, mappings and specifications can be saved.",
            "Use a specification that holds only such values; objects such as a "
            "scikit-learn classifier cannot be saved in a specification file.",
            value,
        )
    )


def _hash_name(cls: type) -> str:
    try:
        return type_name(cls)
    except SpecError:
        return f"{cls.__module__}.{cls.__qualname__}"


def _encode_object(obj: object, *, for_hash: bool) -> dict[str, Any]:
    cls = type(obj)
    data: dict[str, Any] = {"type": _hash_name(cls) if for_hash else type_name(cls)}
    if not dataclasses.is_dataclass(obj) and _is_metric_class(cls):
        _check_stateless_metric(obj)
        return data
    assert dataclasses.is_dataclass(obj)
    for f in dataclasses.fields(obj):
        if not f.init:
            continue
        if for_hash and f.name in _HASH_IGNORED:
            continue
        value = getattr(obj, f.name)
        if f.metadata.get("omit_if_default"):
            if f.default is not dataclasses.MISSING and value == f.default:
                continue
            if f.default_factory is not dataclasses.MISSING and value == f.default_factory():
                continue
        if _is_cohort(cls) and f.name == "definition" and isinstance(value, str):
            data[f.name] = json.loads(value)
        elif for_hash and _is_sklearn_classifier(cls) and f.name == "classifier":
            data[f.name] = _hash_sklearn_value(value, seen=set())
        else:
            data[f.name] = _encode_value(value, for_hash=for_hash)
    return data


def encode(obj: object) -> dict[str, Any]:
    """Return a specification as a JSON-compatible dict.

    Every field is written, including those at their default value. Nested
    specifications are objects with their own ``"type"``, tuples are lists, and a cohort
    definition is embedded as an object.

    Args:
        obj: A specification: an instance of a built-in or registered dataclass.

    Returns:
        ``{"type": "<registered name>", ...fields}``.

    Raises:
        SpecError: If ``obj`` or anything in it cannot be saved.
    """
    is_metric = not isinstance(obj, type) and _is_metric_class(type(obj))
    if (not dataclasses.is_dataclass(obj) and not is_metric) or isinstance(obj, type):
        raise SpecError(
            message(
                "Only specifications can be encoded.",
                "A specification is an instance of a frozen dataclass.",
                "Pass a specification such as a Problem or an estimator.",
                obj,
            )
        )
    return _encode_object(obj, for_hash=False)


def _shape_error(what: str, why: str, got: object) -> SpecError:
    return SpecError(message(what, why, "Check the file against the documented format.", got))


def _decode_value(value: object) -> object:
    if isinstance(value, list):
        return tuple(_decode_value(item) for item in value)
    if isinstance(value, dict):
        if "type" in value:
            return _decode_object(value)
        return {key: _decode_value(item) for key, item in value.items()}
    return value


def _decode_object(data: Mapping[str, Any], default: type | None = None) -> object:
    name = data.get("type")
    if name is None and default is not None:
        cls = default
    elif isinstance(name, str):
        cls = _lookup(name)
    else:
        raise _shape_error("An object has a 'type' that is not text.", "It names a class.", name)
    if not dataclasses.is_dataclass(cls):
        if _is_metric_class(cls):
            unknown = sorted(set(data) - {"type", "schema"})
            if unknown:
                raise _shape_error(
                    f"The {cls.__name__} has fields this version does not know: "
                    f"{', '.join(unknown)}.",
                    "A file must contain only the fields of its type.",
                    unknown,
                )
            try:
                return cls()
            except SpecError:
                raise
            except (TypeError, ValueError) as error:
                raise _shape_error(
                    f"The {cls.__name__} could not be built from the file.",
                    str(error),
                    dict(data),
                ) from error
        raise _shape_error(
            f"The type {name!r} is not a specification.",
            "Only dataclasses are decoded from JSON.",
            name,
        )
    fields = {f.name: f for f in dataclasses.fields(cls) if f.init}
    unknown = sorted(set(data) - set(fields) - {"type", "schema"})
    if unknown:
        raise _shape_error(
            f"The {cls.__name__} has fields this version does not know: {', '.join(unknown)}.",
            "A file must contain only the fields of its type.",
            unknown,
        )
    missing = sorted(
        key
        for key, f in fields.items()
        if key not in data
        and f.default is dataclasses.MISSING
        and f.default_factory is dataclasses.MISSING
    )
    if missing:
        raise _shape_error(
            f"The {cls.__name__} is missing required fields: {', '.join(missing)}.",
            "These fields have no default.",
            missing,
        )
    arguments: dict[str, Any] = {}
    for key in fields:
        if key not in data:
            continue
        value = data[key]
        if _is_cohort(cls) and key == "definition" and isinstance(value, dict):
            arguments[key] = json.dumps(value, ensure_ascii=False)
        else:
            arguments[key] = _decode_value(value)
    try:
        return cls(**arguments)
    except SpecError:
        raise
    except (TypeError, ValueError) as error:
        raise _shape_error(
            f"The {cls.__name__} could not be built from the file.",
            str(error),
            dict(data),
        ) from error


def decode(data: Mapping[str, Any], expected: type[T]) -> T:
    """Rebuild a specification from `encode` output.

    Fields that are absent are given their default value.

    Args:
        data: The encoded specification.
        expected: The class (or a base class) the result must be an instance of. It is
            also used when ``data`` has no ``"type"``.

    Returns:
        The specification.

    Raises:
        SpecError: If the data has the wrong shape or is not an ``expected``.
        MissingDependencyError: If a type name is not known to this installation.
    """
    if not isinstance(data, Mapping):
        raise _shape_error(
            f"A {expected.__name__} must be a JSON object.",
            "Specifications are encoded as objects.",
            data,
        )
    result = _decode_object(data, expected)
    if not isinstance(result, expected):
        raise _shape_error(
            f"Expected a {expected.__name__}, but the data holds a {type(result).__name__}.",
            "The data does not hold the kind of specification that was asked for.",
            data.get("type"),
        )
    return result


def to_json(obj: object, *, kind: str) -> str:
    """Return a specification as versioned JSON text.

    Args:
        obj: The specification.
        kind: The kind of file, such as ``"problem"``; it goes into ``"schema"``.

    Returns:
        JSON text whose top-level object carries ``"schema": "prognos.<kind>/1.0"``.

    Raises:
        SpecError: If the specification cannot be saved.
    """
    data = encode(obj)
    major, minor = SCHEMA_VERSION
    document = {"schema": f"prognos.{kind}/{major}.{minor}", **data}
    return json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False)


def from_json(text: str, expected: type[T], *, kind: str) -> T:
    """Rebuild a specification from `to_json` output.

    Files of every earlier or equal minor version of the current major are read, with
    defaults filled in. A newer version is refused.

    Args:
        text: JSON text, not a path.
        expected: The class the result must be an instance of.
        kind: The kind of file expected in ``"schema"``.

    Returns:
        The specification.

    Raises:
        SpecError: If the text is not JSON, not of this kind, or of an unknown version.
        MissingDependencyError: If a type name is not known to this installation.
    """
    if not isinstance(text, str):
        raise SpecError(
            message(
                f"A {kind} must be given as JSON text.",
                "from_json reads text, not a path or a file object.",
                "Read the file first, for example with pathlib.Path(path).read_text().",
                text,
            )
        )
    try:
        data = json.loads(text)
    except json.JSONDecodeError as error:
        stripped = text.strip()
        looks_like_path = stripped.lower().endswith(".json") and not stripped.startswith("{")
        fix = (
            f"Read the file first with pathlib.Path({stripped!r}).read_text(encoding='utf-8'), "
            "then pass the JSON text to from_json()."
            if looks_like_path
            else f"Pass the text written by to_json for a {kind}."
        )
        raise SpecError(
            message(
                f"The text is not valid JSON: {error.msg} at line {error.lineno}.",
                f"A {kind} file is JSON text, not a file path.",
                fix,
                text[:80],
            )
        ) from error
    if not isinstance(data, dict):
        raise _shape_error(
            f"A {kind} file must hold a JSON object.", "It holds another value.", data
        )
    schema = data.get("schema")
    match = _SCHEMA.match(schema) if isinstance(schema, str) else None
    if match is None or match.group(1) != kind:
        raise SpecError(
            message(
                f"The text is not a prognos {kind} file.",
                f"Its 'schema' must have the form 'prognos.{kind}/<major>.<minor>'.",
                f"Pass the text written by to_json for a {kind}.",
                schema,
            )
        )
    major, minor = int(match.group(2)), int(match.group(3))
    current_major, current_minor = SCHEMA_VERSION
    if major != current_major or minor > current_minor:
        raise SpecError(
            message(
                f"The {kind} file has schema version {major}.{minor}, which this version "
                f"of prognos does not read.",
                f"This version reads versions {current_major}.0 to "
                f"{current_major}.{current_minor}.",
                f"Install a prognos version that reads schema {major}.{minor}.",
                schema,
            )
        )
    return decode(data, expected)


def spec_hash(obj: object) -> str:
    """Return the specification hash: SHA-256 of the canonical JSON.

    The canonical JSON has sorted keys, no insignificant whitespace, every default filled
    in, and no fields called ``name`` or ``description`` at any level. An unregistered
    extension class is named by its module and qualified name.

    Args:
        obj: The specification.

    Returns:
        The hash as 64 lowercase hexadecimal characters.

    Raises:
        SpecError: If the specification holds a value that cannot be written as JSON.
    """
    is_metric = not isinstance(obj, type) and _is_metric_class(type(obj))
    if (not dataclasses.is_dataclass(obj) and not is_metric) or isinstance(obj, type):
        raise SpecError(
            message(
                "Only specifications can be hashed.",
                "A specification is an instance of a frozen dataclass.",
                "Pass a specification such as a Problem or an estimator.",
                obj,
            )
        )
    canonical = json.dumps(
        _encode_object(obj, for_hash=True),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
