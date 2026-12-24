"""Scikit-learn classifier wrapper and local ``skops`` persistence."""

from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import zipfile
import zlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from prognos._engine.parquet import read_parquet, write_parquet
from prognos._errors import (
    DataError,
    MissingDependencyError,
    SpecError,
    check_format,
    is_int,
    message,
)
from prognos._seeds import derive_seed
from prognos.extend import Features, FittedEstimator, TrainingData

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from prognos.models import SklearnClassifier

__all__ = [
    "SklearnFitted",
    "clone_sklearn",
    "dump_skops",
    "fit_sklearn",
    "load_sklearn",
    "load_skops",
    "sklearn_state_digest",
]

_FORMAT_VERSION = (1, 0)
_FORMAT = "prognos.skops/{}.{}".format(*_FORMAT_VERSION)

# Explicit, finite allowlist of exact skops type names accepted beyond skops's built-in
# trusted types. Never trust by package prefix.
_ALLOWED_SKOPS_TYPES: frozenset[str] = frozenset(
    {
        "collections.OrderedDict",
        "numpy.dtype",
        "scipy.sparse._csc.csc_array",
        "scipy.sparse._csc.csc_matrix",
        "scipy.sparse._csr.csr_array",
        "scipy.sparse._csr.csr_matrix",
        "sklearn._loss._loss.CyExponentialLoss",
        "sklearn._loss._loss.CyHalfBinomialLoss",
        "sklearn._loss.link.HalfLogitLink",
        "sklearn._loss.link.Interval",
        "sklearn._loss.link.LogitLink",
        "sklearn._loss.loss.ExponentialLoss",
        "sklearn._loss.loss.HalfBinomialLoss",
        "sklearn.calibration._CalibratedClassifier",
        "sklearn.calibration._SigmoidCalibration",
        "sklearn.ensemble._hist_gradient_boosting.binning._BinMapper",
        "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
        "sklearn.neural_network._stochastic_optimizers.AdamOptimizer",
        "sklearn.neural_network._stochastic_optimizers.SGDOptimizer",
        "sklearn.tree._tree.Tree",
        "sklearn.utils._bunch.Bunch",
    }
)

_ESTIMATOR_JSON_REQUIRED: frozenset[str] = frozenset(
    {
        "format",
        "shareable",
        "n_features",
        "positive_index",
        "classifier_type",
        "sklearn_version",
        "skops_version",
    }
)
_ESTIMATOR_JSON_ALLOWED: frozenset[str] = _ESTIMATOR_JSON_REQUIRED | frozenset({"injected_params"})
_DEPRECATED_N_JOBS_TYPES: frozenset[str] = frozenset({"LogisticRegression", "LogisticRegressionCV"})


def _sklearn() -> Any:
    try:
        import sklearn
        import sklearn.base
    except ImportError as error:
        raise MissingDependencyError(
            message(
                "The scikit-learn package is not installed.",
                "SklearnClassifier fits scikit-learn classifiers.",
                'Install it with: pip install "prognos[sklearn]".',
                "import sklearn",
            )
        ) from error
    return sklearn


def _skops() -> Any:
    try:
        import skops
        import skops.io
    except ImportError as error:
        raise MissingDependencyError(
            message(
                "The skops package is not installed.",
                "SklearnClassifier models are saved locally with skops.",
                'Install it with: pip install "prognos[sklearn]".',
                "import skops",
            )
        ) from error
    return skops


def _skops_exceptions(skops: Any) -> tuple[type[BaseException], ...]:
    exc_mod = getattr(skops.io, "exceptions", None)
    found: list[type[BaseException]] = []
    for attr in ("UntrustedTypesFoundException", "UnsupportedTypeException"):
        exc = getattr(exc_mod, attr, None)
        if isinstance(exc, type) and issubclass(exc, BaseException):
            found.append(exc)
    return tuple(found)


def _covariate_ids(features: Features) -> NDArray[np.int64]:
    return np.asarray(
        features.reference.column("covariate_id").to_numpy(zero_copy_only=False),
        dtype=np.int64,
    )


def clone_sklearn(classifier: Any, params: Mapping[str, Any] | None = None) -> Any:
    """Return an unfitted clone of ``classifier`` with optional ``params`` applied."""
    sklearn = _sklearn()
    try:
        cloned = sklearn.base.clone(classifier)
    except (TypeError, ValueError) as error:
        raise SpecError(
            message(
                "SklearnClassifier could not clone the classifier.",
                f"scikit-learn's clone() raised {type(error).__name__}: {error}",
                "Pass a standard unfitted scikit-learn estimator whose constructor parameters "
                "match its attributes.",
                type(classifier).__name__,
            )
        ) from error
    if params:
        set_params = getattr(cloned, "set_params", None)
        if not callable(set_params):
            raise SpecError(
                message(
                    "The classifier has no set_params method for hyperparameter search.",
                    "Setting searched parameters uses scikit-learn's set_params().",
                    "Pass a standard scikit-learn classifier.",
                    type(cloned).__name__,
                )
            )
        try:
            cloned.set_params(**params)
        except (TypeError, ValueError) as error:
            raise SpecError(
                message(
                    f"The classifier rejected search parameter(s) {sorted(params)}.",
                    f"scikit-learn raised {type(error).__name__}: {error}",
                    "Use parameter names accepted by classifier.get_params(deep=True).",
                    dict(params),
                )
            ) from error
    return cloned


def dump_skops(obj: Any, path: str | os.PathLike[str]) -> None:
    """Write a scikit-learn object to ``path`` using ``skops``."""
    skops = _skops()
    extra_errors = _skops_exceptions(skops)
    try:
        skops.io.dump(obj, str(path))
    except (TypeError, ValueError, OSError, *extra_errors) as error:
        raise SpecError(
            message(
                "The scikit-learn classifier could not be saved with skops.",
                f"skops raised {type(error).__name__}: {error}",
                "Use a standard scikit-learn classifier whose attributes are supported by skops.",
                type(obj).__name__,
            )
        ) from error


def _mangled_slot_name(base: type, slot: str) -> str:
    """Return the runtime attribute name for ``slot`` declared on ``base``."""
    prefix = base.__name__.lstrip("_")
    if prefix and slot.startswith("__") and not slot.endswith("__"):
        return f"_{prefix}{slot}"
    return slot


def _iter_slot_values(obj: object) -> list[tuple[str, object]]:
    """Return ``(attr_name, value)`` pairs for all populated ``__slots__`` on ``obj``."""
    found: list[tuple[str, object]] = []
    seen_attrs: set[str] = set()
    for base in type(obj).__mro__:
        slots = base.__dict__.get("__slots__", ())
        slot_names = (slots,) if isinstance(slots, str) else slots
        for slot in slot_names:
            if slot in ("__dict__", "__weakref__"):
                continue
            attr = _mangled_slot_name(base, slot)
            if attr in seen_attrs:
                continue
            seen_attrs.add(attr)
            if hasattr(obj, attr):
                found.append((attr, getattr(obj, attr)))
    return found


def _check_tree_acyclic(
    left: NDArray[Any],
    right: NDArray[Any],
    internal: NDArray[np.bool_],
    n_nodes: int,
    kind: str,
) -> None:
    """Verify every node in ``0..n_nodes - 1`` forms an acyclic graph (no child cycles)."""
    # 0 = unvisited, 1 = on active path, 2 = verified acyclic.
    visit = bytearray(n_nodes)
    for start in range(n_nodes):
        if visit[start] != 0:
            continue
        dfs: list[tuple[int, bool]] = [(start, False)]
        while dfs:
            node, exiting = dfs.pop()
            if exiting:
                visit[node] = 2
                continue
            if visit[node] == 2:
                continue
            if visit[node] == 1:
                raise DataError(
                    message(
                        f"The loaded {kind} contains a cycle in its node structure.",
                        "Decision tree child pointers must form an acyclic graph.",
                        "Load an unmodified model directory written by Model.save.",
                        {"node": node, "n_nodes": n_nodes},
                    )
                )
            visit[node] = 1
            dfs.append((node, True))
            if bool(internal[node]):
                for child in (int(left[node]), int(right[node])):
                    if visit[child] == 1:
                        raise DataError(
                            message(
                                f"The loaded {kind} contains a cycle in its node structure.",
                                "Decision tree child pointers must form an acyclic graph.",
                                "Load an unmodified model directory written by Model.save.",
                                {"node": node, "child": child, "n_nodes": n_nodes},
                            )
                        )
                    if visit[child] == 0:
                        dfs.append((child, False))


def _validate_tree(tree: Any, *, max_features: int | None = None) -> None:
    """Verify structural invariants on a loaded ``sklearn.tree._tree.Tree``."""
    try:
        node_count = int(tree.node_count)
        n_features = int(tree.n_features)
        left = np.asarray(tree.children_left)
        right = np.asarray(tree.children_right)
        feature = np.asarray(tree.feature)
        threshold = np.asarray(tree.threshold)
        value = np.asarray(tree.value)
    except (AttributeError, TypeError, ValueError) as error:
        raise DataError(
            message(
                "The loaded scikit-learn tree has missing or unreadable structure.",
                f"Inspecting tree arrays failed with {type(error).__name__}: {error}",
                "Save the model again with Model.save.",
                type(tree).__name__,
            )
        ) from error
    if node_count < 0 or n_features < 0:
        raise DataError(
            message(
                "The loaded scikit-learn tree has negative dimensions.",
                f"node_count ({node_count}) and n_features ({n_features}) must be non-negative.",
                "Load an unmodified model directory written by Model.save.",
                {"node_count": node_count, "n_features": n_features},
            )
        )
    if max_features is not None and n_features > max_features:
        raise DataError(
            message(
                "The loaded scikit-learn tree expects more features than the model.",
                f"Tree declares n_features={n_features}, exceeding model limit {max_features}.",
                "Load an unmodified model directory written by Model.save.",
                {"n_features": n_features, "max_features": max_features},
            )
        )
    if (
        left.shape != (node_count,)
        or right.shape != (node_count,)
        or feature.shape != (node_count,)
        or threshold.shape != (node_count,)
        or value.ndim < 1
        or value.shape[0] != node_count
    ):
        raise DataError(
            message(
                "The loaded scikit-learn tree arrays have inconsistent shapes.",
                "children_left, children_right, feature, threshold and value must match "
                "node_count.",
                "Load an unmodified model directory written by Model.save.",
                {
                    "node_count": node_count,
                    "children_left": left.shape,
                    "children_right": right.shape,
                    "feature": feature.shape,
                },
            )
        )
    if node_count == 0:
        return
    if not (
        np.issubdtype(left.dtype, np.integer)
        and np.issubdtype(right.dtype, np.integer)
        and np.issubdtype(feature.dtype, np.integer)
    ):
        raise DataError(
            message(
                "The loaded scikit-learn tree index arrays are not integers.",
                "Tree child and feature indices must be integer arrays.",
                "Load an unmodified model directory written by Model.save.",
                (str(left.dtype), str(right.dtype), str(feature.dtype)),
            )
        )
    feat_upper = n_features if max_features is None else min(n_features, max_features)
    bad_left = bool(np.any((left < -1) | (left >= node_count)))
    bad_right = bool(np.any((right < -1) | (right >= node_count)))
    bad_feat = bool(np.any((feature < -2) | (feature >= feat_upper)))
    is_leaf = (left == -1) & (right == -1)
    internal = ~is_leaf
    bad_internal = bool(np.any(internal & ((left < 0) | (right < 0) | (feature < 0))))
    if bad_left or bad_right or bad_feat or bad_internal:
        raise DataError(
            message(
                "The loaded scikit-learn tree has out-of-bounds node or feature indices.",
                "Child indices must lie in [-1, node_count - 1] and feature indices in "
                "[-2, n_features - 1], with internal nodes having valid children and features.",
                "Load an unmodified model directory written by Model.save.",
                {"node_count": node_count, "n_features": n_features, "max_features": max_features},
            )
        )
    _check_tree_acyclic(left, right, internal, node_count, "scikit-learn tree")


def _validate_tree_predictor(predictor: Any, *, max_features: int | None = None) -> None:
    """Verify structural invariants on a loaded HistGradientBoosting ``TreePredictor``."""
    nodes = getattr(predictor, "nodes", None)
    required = {"is_leaf", "left", "right", "feature_idx"}
    if (
        not isinstance(nodes, np.ndarray)
        or nodes.ndim != 1
        or nodes.dtype.names is None
        or not (required <= set(nodes.dtype.names))
    ):
        raise DataError(
            message(
                "The loaded HistGradientBoosting tree has invalid or missing node structure.",
                "TreePredictor.nodes must be a 1-D structured array with is_leaf, left, right "
                "and feature_idx fields.",
                "Load an unmodified model directory written by Model.save.",
                type(nodes).__name__,
            )
        )
    n_nodes = int(nodes.shape[0])
    if n_nodes == 0:
        return
    left_all = np.asarray(nodes["left"])
    right_all = np.asarray(nodes["right"])
    feat_all = np.asarray(nodes["feature_idx"])
    if not (
        np.issubdtype(left_all.dtype, np.integer)
        and np.issubdtype(right_all.dtype, np.integer)
        and np.issubdtype(feat_all.dtype, np.integer)
    ):
        raise DataError(
            message(
                "The loaded HistGradientBoosting tree index fields are not integers.",
                "left, right and feature_idx must be integer fields.",
                "Load an unmodified model directory written by Model.save.",
                (str(left_all.dtype), str(right_all.dtype), str(feat_all.dtype)),
            )
        )
    internal = ~np.asarray(nodes["is_leaf"], dtype=bool)
    if not np.any(internal):
        return
    left = left_all[internal]
    right = right_all[internal]
    feat = feat_all[internal]
    bad_feat_upper = max_features is not None and bool(np.any(feat >= max_features))
    if (
        bool(np.any((left < 0) | (left >= n_nodes)))
        or bool(np.any((right < 0) | (right >= n_nodes)))
        or bool(np.any(feat < 0))
        or bad_feat_upper
    ):
        raise DataError(
            message(
                "The loaded HistGradientBoosting tree has out-of-bounds node indices.",
                "Internal tree predictor nodes must reference valid child and feature indices.",
                "Load an unmodified model directory written by Model.save.",
                {"n_nodes": n_nodes, "max_features": max_features},
            )
        )
    _check_tree_acyclic(left_all, right_all, internal, n_nodes, "HistGradientBoosting tree")
    names = set(nodes.dtype.names)
    if "is_categorical" in names:
        cat_internal = internal & np.asarray(nodes["is_categorical"], dtype=bool)
        if np.any(cat_internal):
            raw_bitsets = getattr(predictor, "raw_left_cat_bitsets", None)
            binned_bitsets = getattr(predictor, "binned_left_cat_bitsets", None)
            if (
                "bitset_idx" not in names
                or not isinstance(raw_bitsets, np.ndarray)
                or raw_bitsets.ndim != 2
                or not isinstance(binned_bitsets, np.ndarray)
                or binned_bitsets.ndim != 2
            ):
                raise DataError(
                    message(
                        "The loaded HistGradientBoosting tree has invalid categorical bitsets.",
                        "Categorical nodes require bitset_idx and 2-D raw/binned bitset arrays.",
                        "Load an unmodified model directory written by Model.save.",
                        {"n_nodes": n_nodes},
                    )
                )
            bitset_idx = np.asarray(nodes["bitset_idx"])[cat_internal]
            max_bitsets = min(int(raw_bitsets.shape[0]), int(binned_bitsets.shape[0]))
            if not np.issubdtype(bitset_idx.dtype, np.integer) or bool(
                np.any((bitset_idx < 0) | (bitset_idx >= max_bitsets))
            ):
                raise DataError(
                    message(
                        "The loaded HistGradientBoosting tree has out-of-bounds bitset indices.",
                        f"Categorical bitset_idx must lie in [0, {max_bitsets - 1}].",
                        "Load an unmodified model directory written by Model.save.",
                        {"max_bitsets": max_bitsets},
                    )
                )


def _validate_skops_object(root: Any, *, max_features: int | None = None) -> None:
    """Walk a deserialized scikit-learn object and validate any embedded tree structures."""
    stack: list[tuple[Any, int | None]] = [(root, max_features)]
    # Map object id -> tightest feature limit already validated for that object.
    seen: dict[int, int | None] = {}
    while stack:
        current, limit = stack.pop()
        if current is None or isinstance(current, (bool, int, float, str, bytes)):
            continue
        n_feat_in = getattr(current, "n_features_in_", None)
        if isinstance(n_feat_in, (int, np.integer)) and not isinstance(n_feat_in, bool):
            n_val = int(n_feat_in)
            if n_val >= 0:
                limit = n_val if limit is None else min(limit, n_val)
        obj_id = id(current)
        if obj_id in seen:
            prev = seen[obj_id]
            if limit is None or (prev is not None and prev <= limit):
                continue
        seen[obj_id] = limit
        cls = type(current)
        full_name = f"{cls.__module__}.{cls.__name__}"
        if full_name == "sklearn.tree._tree.Tree":
            _validate_tree(current, max_features=limit)
            continue
        if full_name == "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor":
            _validate_tree_predictor(current, max_features=limit)
            continue
        if isinstance(current, np.ndarray):
            if current.dtype.hasobject:
                stack.extend((item, limit) for item in current.ravel().tolist())
            continue
        if isinstance(current, Mapping):
            stack.extend((key, limit) for key in current)
            stack.extend((val, limit) for val in current.values())
            continue
        if isinstance(current, (list, tuple, set, frozenset)):
            stack.extend((item, limit) for item in current)
            continue
        inst_dict = getattr(current, "__dict__", None)
        if isinstance(inst_dict, Mapping):
            stack.extend((val, limit) for val in inst_dict.values())
        for _, slot_val in _iter_slot_values(current):
            stack.append((slot_val, limit))


def load_skops(path: str | os.PathLike[str], *, max_features: int | None = None) -> Any:
    """Load a ``skops`` file after verifying every unlisted type is in the exact allowlist."""
    skops = _skops()
    target = Path(path)
    if not target.is_file():
        raise DataError(
            message(
                "The saved skops file is missing.",
                "SklearnClassifier stores its serialized object in a .skops file.",
                "Copy the whole saved model or result directory together.",
                str(target),
            )
        )
    load_errors = (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        RuntimeError,
        zipfile.BadZipFile,
        zlib.error,
        EOFError,
        ImportError,
        *_skops_exceptions(skops),
    )
    try:
        untrusted = list(skops.io.get_untrusted_types(file=str(target)))
    except MissingDependencyError:
        raise
    except load_errors as error:
        raise DataError(
            message(
                "The saved skops file could not be inspected.",
                f"Reading type metadata failed with {type(error).__name__}: {error}",
                "Save the model again with Model.save.",
                str(target),
            )
        ) from error
    unsafe = [
        name for name in untrusted if not isinstance(name, str) or name not in _ALLOWED_SKOPS_TYPES
    ]
    if unsafe:
        raise DataError(
            message(
                "The saved skops file references types outside the safe allowlist.",
                "prognos refuses to instantiate unvetted Python types from a skops archive.",
                "Only load models saved from supported standard scikit-learn classifiers.",
                unsafe,
            )
        )
    allowed = [name for name in untrusted if name in _ALLOWED_SKOPS_TYPES]
    try:
        loaded = skops.io.load(str(target), trusted=allowed)
    except MissingDependencyError:
        raise
    except load_errors as error:
        raise DataError(
            message(
                "The saved skops file could not be loaded.",
                f"skops raised {type(error).__name__}: {error}",
                "Save the model again with Model.save.",
                str(target),
            )
        ) from error
    _validate_skops_object(loaded, max_features=max_features)
    return loaded


def _normalize_state(value: object, *, seen: set[int]) -> object:
    """Normalize a fitted scikit-learn object into deterministic JSON-compatible data."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else {"__float__": repr(value)}
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"__bytes__": hashlib.sha256(bytes(value)).hexdigest()}
    if isinstance(value, np.generic):
        return {"__np_scalar__": value.dtype.str, "v": _normalize_state(value.item(), seen=seen)}
    if isinstance(value, np.ndarray):
        if value.dtype.names is not None:
            return {
                "__ndarray_struct__": {
                    field_name: _normalize_state(value[field_name], seen=seen)
                    for field_name in value.dtype.names
                },
                "shape": list(value.shape),
            }
        if value.dtype.hasobject:
            return {
                "__ndarray_obj__": [_normalize_state(item, seen=seen) for item in value.tolist()],
                "dtype": value.dtype.str,
                "shape": list(value.shape),
            }
        raw = np.ascontiguousarray(value).tobytes()
        return {
            "__ndarray__": hashlib.sha256(raw).hexdigest(),
            "dtype": value.dtype.str,
            "shape": list(value.shape),
        }
    if isinstance(value, np.dtype):
        return {"__dtype__": value.str}
    if isinstance(value, np.random.RandomState):
        return {"__random_state__": _normalize_state(value.get_state(), seen=seen)}
    if isinstance(value, np.random.Generator):
        return {"__generator__": _normalize_state(value.bit_generator.state, seen=seen)}
    if isinstance(value, type):
        return {"__type__": f"{value.__module__}.{value.__qualname__}"}
    from scipy.sparse import csr_array, issparse

    if issparse(value):
        csr = csr_array(cast("Any", value))
        csr.sort_indices()
        return {
            "__sparse__": f"{type(value).__module__}.{type(value).__qualname__}",
            "shape": list(csr.shape),
            "data": _normalize_state(csr.data, seen=seen),
            "indices": _normalize_state(csr.indices.astype(np.int64, copy=False), seen=seen),
            "indptr": _normalize_state(csr.indptr.astype(np.int64, copy=False), seen=seen),
        }
    if isinstance(value, Mapping):
        items = [
            [_normalize_state(k, seen=seen), _normalize_state(v, seen=seen)]
            for k, v in value.items()
        ]
        items.sort(key=lambda pair: json.dumps(pair[0], sort_keys=True, allow_nan=False))
        return {"__mapping__": items}
    if isinstance(value, (list, tuple)):
        return {
            "__seq__": type(value).__name__,
            "items": [_normalize_state(item, seen=seen) for item in value],
        }
    if isinstance(value, (set, frozenset)):
        encoded = [_normalize_state(item, seen=seen) for item in value]
        encoded.sort(key=lambda item: json.dumps(item, sort_keys=True, allow_nan=False))
        return {"__set__": encoded}
    cls = type(value)
    tag = f"{cls.__module__}.{cls.__qualname__}"
    obj_id = id(value)
    if obj_id in seen:
        return {"__cycle__": tag}
    seen.add(obj_id)
    try:
        if isinstance(value, functools.partial):
            return {
                "__partial__": tag,
                "func": _normalize_state(value.func, seen=seen),
                "args": _normalize_state(value.args, seen=seen),
                "keywords": _normalize_state(value.keywords or {}, seen=seen),
            }
        if callable(value):
            func = getattr(value, "__func__", None)
            bound_self = getattr(value, "__self__", None)
            if func is not None and bound_self is not None:
                return {
                    "__method__": f"{func.__module__}.{func.__qualname__}",
                    "self": _normalize_state(bound_self, seen=seen),
                }
            code = getattr(value, "__code__", None)
            if code is not None:
                mod = getattr(value, "__module__", None)
                qual = getattr(value, "__qualname__", None) or getattr(value, "__name__", None)
                info: dict[str, object] = {
                    "__callable__": f"{mod}.{qual}" if mod and qual else tag,
                    "code": hashlib.sha256(code.co_code).hexdigest(),
                    "consts": _normalize_state(code.co_consts, seen=seen),
                    "defaults": _normalize_state(getattr(value, "__defaults__", None), seen=seen),
                    "kwdefaults": _normalize_state(
                        getattr(value, "__kwdefaults__", None), seen=seen
                    ),
                }
                closure = getattr(value, "__closure__", None)
                if closure:
                    info["closure"] = [
                        _normalize_state(cell.cell_contents, seen=seen) for cell in closure
                    ]
                return info
            # Builtin C function or callable without __code__ or instance state.
            mod = getattr(value, "__module__", None)
            qual = getattr(value, "__qualname__", None) or getattr(value, "__name__", None)
            if (
                mod
                and qual
                and not getattr(value, "__dict__", None)
                and not _iter_slot_values(value)
            ):
                return {"__callable__": f"{mod}.{qual}"}
        getstate = getattr(value, "__getstate__", None)
        if callable(getstate):
            state = getstate()
            if state is not None:
                return {"__obj__": tag, "state": _normalize_state(state, seen=seen)}
        attrs: dict[str, object] = {}
        inst_dict = getattr(value, "__dict__", None)
        if isinstance(inst_dict, Mapping) and inst_dict:
            attrs.update(inst_dict)
        for slot_name, slot_val in _iter_slot_values(value):
            attrs[slot_name] = slot_val
        if attrs:
            return {"__obj__": tag, "attrs": _normalize_state(attrs, seen=seen)}
        reduce_ex = getattr(value, "__reduce_ex__", None)
        if callable(reduce_ex):
            try:
                reduced = reduce_ex(4)
            except Exception:
                reduced = None
            if isinstance(reduced, str):
                return {"__reduce_name__": tag, "name": reduced}
            if isinstance(reduced, tuple) and len(reduced) >= 2:
                return {"__reduce__": tag, "parts": _normalize_state(reduced, seen=seen)}
        return {"__stateless__": tag}
    finally:
        seen.remove(obj_id)


def sklearn_state_digest(classifier: Any) -> str:
    """Return a deterministic SHA-256 digest of a fitted scikit-learn classifier's state."""
    normalized = _normalize_state(classifier, seen=set())
    canonical = json.dumps(
        normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class SklearnFitted(FittedEstimator):
    """Fitted state of a `SklearnClassifier` model."""

    __slots__ = ("_classifier", "_covariate_ids", "_injected_params", "_positive_index")

    def __init__(
        self,
        classifier: Any,
        *,
        covariate_ids: Sequence[int] | NDArray[np.int64],
        positive_index: int,
        injected_params: Mapping[str, Any] | None = None,
    ) -> None:
        self._classifier = classifier
        self._covariate_ids = np.asarray(covariate_ids, dtype=np.int64)
        self._covariate_ids.flags.writeable = False
        self._positive_index = int(positive_index)
        self._injected_params: dict[str, Any] = (
            {} if injected_params is None else dict(injected_params)
        )

    @property
    def classifier(self) -> Any:
        """The fitted scikit-learn classifier."""
        return self._classifier

    @property
    def injected_params(self) -> Mapping[str, Any]:
        """Original values of parameters injected during fitting (e.g. ``random_state: None``)."""
        return dict(self._injected_params)

    def predict_risk(
        self, features: Features, *, horizons: Sequence[int] | None = None
    ) -> NDArray[np.float64]:
        """Return the predicted risk for each row from ``predict_proba``."""
        expected = self._covariate_ids.size
        got = features.shape[1]
        if got != expected:
            raise DataError(
                message(
                    f"SklearnClassifier expected {expected} covariates and got {got}.",
                    "The prediction features must have the same columns, in order, as training.",
                    "Pass features produced by the model's preprocessing, "
                    "or call predict(model, data).",
                    got,
                )
            )
        got_ids = _covariate_ids(features)
        if not np.array_equal(got_ids, self._covariate_ids):
            raise DataError(
                message(
                    "SklearnClassifier covariates do not match training order or ids.",
                    "Each feature column must correspond to the same covariate_id as at fit time.",
                    "Pass features produced by the model's preprocessing, "
                    "or call predict(model, data).",
                    {
                        "expected": expected,
                        "matched": int(np.count_nonzero(got_ids == self._covariate_ids)),
                    },
                )
            )
        if features.n_rows == 0:
            return np.empty(0, dtype=np.float64)
        try:
            probs = np.asarray(self._classifier.predict_proba(features.to_csr()), dtype=np.float64)
        except (ValueError, TypeError) as error:
            raise DataError(
                message(
                    f"{type(self._classifier).__name__}.predict_proba failed: {error}",
                    "The classifier rejected the preprocessed CSR matrix.",
                    "Check preprocessing (such as Impute() or a classifier that accepts CSR).",
                    type(self._classifier).__name__,
                )
            ) from error
        if probs.shape != (features.n_rows, 2):
            raise DataError(
                message(
                    "predict_proba returned an unexpected shape.",
                    f"Expected ({features.n_rows}, 2) probabilities for binary outcomes.",
                    "Pass a binary classifier whose predict_proba returns two columns.",
                    probs.shape,
                )
            )
        if not np.all(np.isfinite(probs)):
            raise DataError(
                message(
                    "predict_proba returned non-finite probabilities.",
                    "Predicted risks must be finite probabilities in [0, 1].",
                    "Check the classifier and preprocessing for missing or infinite values.",
                    "non-finite probabilities",
                )
            )
        risk = probs[:, self._positive_index]
        if not np.all((risk >= -1e-12) & (risk <= 1.0 + 1e-12)):
            raise DataError(
                message(
                    "predict_proba returned values outside [0, 1].",
                    "Predicted risks must be finite probabilities.",
                    "Check the classifier implementation.",
                    (float(np.min(risk)), float(np.max(risk))),
                )
            )
        return np.ascontiguousarray(np.clip(risk, 0.0, 1.0))

    def importance(self) -> Mapping[int, float] | None:
        """Return feature importances or linear coefficients when the classifier provides them."""
        raw: NDArray[np.float64] | None = None
        if hasattr(self._classifier, "feature_importances_"):
            values = np.asarray(self._classifier.feature_importances_, dtype=np.float64)
            if values.ndim == 1 and values.size == self._covariate_ids.size:
                raw = values
        elif hasattr(self._classifier, "coef_"):
            coef = np.asarray(self._classifier.coef_, dtype=np.float64)
            if coef.ndim == 2 and coef.shape[0] == 1:
                coef = coef.reshape(-1)
            if coef.ndim == 1 and coef.size == self._covariate_ids.size:
                raw = coef
        if raw is None:
            return None
        return {
            int(cid): float(val)
            for cid, val in zip(self._covariate_ids.tolist(), raw.tolist(), strict=True)
            if val != 0.0 and math.isfinite(val)
        }

    def save(self, directory: str | os.PathLike[str]) -> None:
        """Write the fitted classifier locally with ``skops`` (marked unshareable)."""
        import pyarrow as pa

        sklearn = _sklearn()
        skops = _skops()
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        write_parquet(
            pa.table({"covariate_id": pa.array(self._covariate_ids, type=pa.int64())}),
            target / "covariates.parquet",
        )
        dump_skops(self._classifier, target / "classifier.skops")
        payload: dict[str, Any] = {
            "format": _FORMAT,
            "shareable": False,
            "n_features": int(self._covariate_ids.size),
            "positive_index": self._positive_index,
            "classifier_type": (
                f"{type(self._classifier).__module__}.{type(self._classifier).__qualname__}"
            ),
            "sklearn_version": str(sklearn.__version__),
            "skops_version": str(skops.__version__),
        }
        if self._injected_params:
            payload["injected_params"] = dict(self._injected_params)
        (target / "estimator.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )


def _owner_type_name(clf: Any, deep_params: Mapping[str, Any], param_key: str) -> str:
    """Return the class name of the estimator owning ``param_key`` in ``deep_params``."""
    if "__" not in param_key:
        return type(clf).__name__
    prefix = param_key.rsplit("__", 1)[0]
    owner = deep_params.get(prefix)
    return type(owner).__name__ if owner is not None else type(clf).__name__


def fit_sklearn(spec: SklearnClassifier, training: TrainingData) -> SklearnFitted:
    """Clone and fit a scikit-learn classifier on binary training data."""
    if training.outcome.shape != (training.features.n_rows,):
        raise DataError(
            message(
                "The outcome and the covariates have different numbers of rows.",
                "Each row of the feature matrix needs one outcome.",
                "Pass outcomes matching the rows of training.features.",
                (training.outcome.shape, training.features.n_rows),
            )
        )
    if not training.outcome.any() or bool(training.outcome.all()):
        raise DataError(
            message(
                "SklearnClassifier needs both outcomes and non-outcomes in training.",
                "A binary classifier cannot fit when every row has the same outcome.",
                "Check the target cohort, outcome cohort, time-at-risk, or fold size.",
                {"n": int(training.outcome.size), "outcomes": int(training.outcome.sum())},
            )
        )
    if training.features.shape[1] == 0:
        raise DataError(
            message(
                "No covariates remain to fit SklearnClassifier on.",
                "scikit-learn classifiers require at least one feature column.",
                "Check covariates or relax RemoveRareCovariates(min_fraction=...).",
                training.features.shape,
            )
        )
    clf = clone_sklearn(spec.classifier)
    deep_params = clf.get_params(deep=True)
    updates: dict[str, Any] = {}
    injected: dict[str, Any] = {}
    for key in sorted(deep_params):
        value = deep_params[key]
        if (key == "random_state" or key.endswith("__random_state")) and value is None:
            updates[key] = int(derive_seed(training.seed, f"sklearn.{key}") % (2**31 - 1))
            injected[key] = None
        elif (
            (key == "n_jobs" or key.endswith("__n_jobs"))
            and value is None
            and int(training.threads) > 1
            and _owner_type_name(clf, deep_params, key) not in _DEPRECATED_N_JOBS_TYPES
        ):
            updates[key] = int(training.threads)
            injected[key] = None
    if updates:
        clf.set_params(**updates)

    y = training.outcome.astype(np.int64)
    try:
        clf.fit(training.features.to_csr(), y)
    except (ValueError, TypeError) as error:
        raise DataError(
            message(
                f"{type(clf).__name__}.fit failed: {error}",
                "The scikit-learn classifier rejected the training features or labels.",
                "Add Impute() or Normalize() in preprocessing if needed, or choose a classifier "
                "that accepts CSR matrices.",
                type(clf).__name__,
            )
        ) from error

    classes = np.asarray(getattr(clf, "classes_", ()))
    if classes.ndim != 1 or classes.size != 2:
        raise DataError(
            message(
                f"{type(clf).__name__} did not fit two binary classes.",
                f"Expected classes_ of length 2 for binary outcomes, got {classes.tolist()!r}.",
                "Check that the training fold contains both outcomes and non-outcomes.",
                classes.tolist(),
            )
        )
    matches = [i for i, label in enumerate(classes.tolist()) if label == 1 or label is True]
    if len(matches) != 1:
        raise DataError(
            message(
                f"Could not identify the positive class in {classes.tolist()!r}.",
                "Expected class 1 or True to appear exactly once in classes_.",
                "Pass a standard scikit-learn binary classifier.",
                classes.tolist(),
            )
        )
    covariate_ids = _covariate_ids(training.features)
    return SklearnFitted(
        clf,
        covariate_ids=covariate_ids,
        positive_index=matches[0],
        injected_params=injected,
    )


def load_sklearn(directory: str | os.PathLike[str]) -> SklearnFitted:
    """Rebuild a `SklearnFitted` saved by `SklearnFitted.save`."""
    import pyarrow as pa

    source = Path(directory)
    try:
        header = json.loads((source / "estimator.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise DataError(
            message(
                "The scikit-learn estimator directory could not be read.",
                f"estimator.json could not be parsed: {error}.",
                "Load a model directory written by Model.save.",
                str(source),
            )
        ) from error
    if not isinstance(header, dict):
        raise DataError(
            message(
                "The saved skops estimator header is not a JSON object.",
                "estimator.json must hold a JSON object written by Model.save.",
                "Load an unmodified model directory written by Model.save.",
                type(header).__name__,
            )
        )
    check_format(header, kind="skops", version=_FORMAT_VERSION, path=source, field="format")
    unknown_keys = sorted(set(header) - _ESTIMATOR_JSON_ALLOWED)
    missing_keys = sorted(_ESTIMATOR_JSON_REQUIRED - set(header))
    if unknown_keys or missing_keys:
        raise DataError(
            message(
                "The saved skops estimator header has unexpected or missing fields.",
                "estimator.json must contain only the fields written by Model.save.",
                "Load an unmodified model directory written by Model.save.",
                {"unknown": unknown_keys, "missing": missing_keys},
            )
        )
    if header.get("shareable") is not False:
        raise DataError(
            message(
                "The saved skops header is missing shareable: false.",
                "SklearnClassifier artifacts are restricted to local comparison only.",
                "Save the model again with Model.save.",
                header.get("shareable"),
            )
        )
    n_features = header.get("n_features")
    pos_idx = header.get("positive_index")
    declared_type = header.get("classifier_type")
    if (
        not is_int(n_features)
        or int(n_features) < 1
        or pos_idx not in (0, 1)
        or isinstance(pos_idx, bool)
        or not isinstance(declared_type, str)
        or not declared_type
    ):
        raise DataError(
            message(
                "The saved skops header has invalid metadata.",
                "n_features must be >= 1, positive_index must be 0 or 1, and classifier_type "
                "must be a non-empty string.",
                "Load an unmodified model directory written by Model.save.",
                {
                    "n_features": n_features,
                    "positive_index": pos_idx,
                    "classifier_type": declared_type,
                },
            )
        )
    n_feat = int(n_features)
    injected_raw = header.get("injected_params")
    if injected_raw is not None:
        if not isinstance(injected_raw, dict) or not all(
            isinstance(k, str)
            and (
                k in ("random_state", "n_jobs")
                or k.endswith("__random_state")
                or k.endswith("__n_jobs")
            )
            and v is None
            for k, v in injected_raw.items()
        ):
            raise DataError(
                message(
                    "The saved skops header has an invalid injected_params field.",
                    "injected_params may only reset injected random_state or n_jobs parameters "
                    "back to None.",
                    "Load an unmodified model directory written by Model.save.",
                    injected_raw,
                )
            )
    try:
        covariates = read_parquet(source / "covariates.parquet")
        if "covariate_id" not in covariates.column_names or covariates.num_rows != n_feat:
            raise ValueError(
                f"covariates.parquet has {covariates.num_rows} rows; expected {n_feat}"
            )
        id_col = covariates.column("covariate_id")
        if id_col.null_count:
            raise ValueError("covariate_id column contains missing values")
        if not pa.types.is_integer(id_col.type):
            raise TypeError("covariate_id column must contain integers")
        ids = np.asarray(id_col.to_numpy(zero_copy_only=False), dtype=np.int64)
        if np.unique(ids).size != ids.size:
            raise ValueError("covariate_id column contains duplicate ids")
    except (OSError, KeyError, TypeError, ValueError, DataError, pa.ArrowInvalid) as error:
        raise DataError(
            message(
                "The saved skops covariates do not match estimator.json.",
                f"Reading covariates.parquet failed: {error}.",
                "Copy the whole saved model directory together.",
                str(source),
            )
        ) from error

    clf = load_skops(source / "classifier.skops", max_features=n_feat)
    for method in ("fit", "predict_proba", "get_params", "set_params"):
        if not callable(getattr(clf, method, None)):
            raise DataError(
                message(
                    "The loaded skops object is not a valid scikit-learn classifier.",
                    f"A loaded SklearnClassifier must expose callable {method}().",
                    "Load a model directory written by Model.save.",
                    type(clf).__name__,
                )
            )
    actual_type = f"{type(clf).__module__}.{type(clf).__qualname__}"
    if actual_type != declared_type:
        raise DataError(
            message(
                "The loaded skops classifier type does not match estimator.json.",
                f"Expected {declared_type!r} and loaded {actual_type!r}.",
                "Load an unmodified model directory written by Model.save.",
                {"expected": declared_type, "found": actual_type},
            )
        )
    if hasattr(clf, "n_features_in_") and int(clf.n_features_in_) != n_feat:
        raise DataError(
            message(
                "The loaded skops classifier feature count disagrees with covariates.parquet.",
                f"Classifier expects {clf.n_features_in_} features and covariates.parquet "
                f"lists {n_feat}.",
                "Copy the whole saved model directory together.",
                (int(clf.n_features_in_), n_feat),
            )
        )
    classes = np.asarray(getattr(clf, "classes_", ()))
    if (
        classes.ndim != 1
        or classes.size != 2
        or not (classes[int(pos_idx)] == 1 or classes[int(pos_idx)] is True)
    ):
        raise DataError(
            message(
                "The loaded skops classifier classes_ do not match positive_index.",
                f"Expected binary classes_ with positive class at index {pos_idx}.",
                "Load an unmodified model directory written by Model.save.",
                {"classes_": classes.tolist(), "positive_index": pos_idx},
            )
        )
    return SklearnFitted(
        clf,
        covariate_ids=ids,
        positive_index=int(pos_idx),
        injected_params=injected_raw,
    )
