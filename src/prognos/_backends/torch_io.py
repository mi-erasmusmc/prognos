"""Safe, pickle-free persistence for PyTorch estimators using safetensors, JSON, and Parquet."""

from __future__ import annotations

import json
import os
import stat
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from prognos._backends._torch_types import (
    FORMAT_NAME,
    FORMAT_VERSION,
    TorchModelConfig,
    import_safetensors,
    import_torch,
)
from prognos._engine.parquet import read_parquet, write_parquet
from prognos._errors import DataError, check_format, is_int, is_number, message

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = [
    "load_torch_estimator",
    "save_torch_estimator",
    "validate_and_load_state_dict",
]

_FORBIDDEN_SUFFIXES: frozenset[str] = frozenset({".pkl", ".pickle", ".pt", ".pth"})


def _reject_json_constant(token: str) -> Any:
    """Reject non-standard JSON constants such as NaN and Infinity."""
    raise ValueError(f"Non-finite JSON constant {token!r} is not allowed")


def _validate_covariate_ids(
    covariate_ids: NDArray[np.int64],
    expected_n: int,
) -> NDArray[np.int64]:
    """Validate that ``covariate_ids`` is a 1D unique int64 array of length ``expected_n``."""
    raw = np.asarray(covariate_ids)
    if raw.ndim != 1:
        raise DataError(
            message(
                "PyTorch covariate_ids must be a one-dimensional array.",
                f"Got a {raw.ndim}-dimensional array of shape {raw.shape}.",
                "Pass a 1D array of int64 covariate ids matching the feature columns.",
                raw.shape,
            )
        )
    if raw.size > 0 and not np.issubdtype(raw.dtype, np.integer):
        raise DataError(
            message(
                "PyTorch covariate_ids must have an integer dtype.",
                f"Found dtype {raw.dtype} instead of signed integer covariate ids.",
                "Pass an int64 array of covariate ids.",
                str(raw.dtype),
            )
        )
    if raw.dtype == np.uint64 and raw.size > 0:
        max_id = int(np.max(raw))
        if max_id > np.iinfo(np.int64).max:
            raise DataError(
                message(
                    "PyTorch covariate_ids exceed the signed 64-bit integer range.",
                    "Covariate ids are persisted as signed int64 in Parquet.",
                    "Use valid signed int64 covariate ids.",
                    max_id,
                )
            )
    ids = np.asarray(raw, dtype=np.int64)
    if ids.size != expected_n:
        raise DataError(
            message(
                "PyTorch covariate_ids length disagrees with config.n_features.",
                f"Expected {expected_n} covariate ids, got {ids.size}.",
                "Ensure covariate_ids aligns column-for-column with the model config.",
                (int(ids.size), expected_n),
            )
        )
    if np.unique(ids).size != ids.size:
        raise DataError(
            message(
                "PyTorch covariate_ids contains duplicate identifiers.",
                "Every feature column must have a distinct covariate_id.",
                "Deduplicate covariates before saving the model.",
                int(ids.size - np.unique(ids).size),
            )
        )
    return ids


def _prepare_cpu_state_dict(
    torch: Any,
    state_dict: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Validate and copy a PyTorch state dict into independent CPU contiguous tensors."""
    if not isinstance(state_dict, Mapping) or len(state_dict) == 0:
        raise DataError(
            message(
                "A PyTorch model with covariates requires a non-empty state_dict to save.",
                "Weights are persisted in weights.safetensors and cannot be empty or missing.",
                "Pass the fitted module's state_dict when saving.",
                type(state_dict).__name__,
            )
        )
    cpu_tensors: dict[str, Any] = {}
    seen_ptrs: set[int] = set()
    for key, value in state_dict.items():
        if not isinstance(key, str) or not key:
            raise DataError(
                message(
                    "PyTorch state_dict keys must be non-empty strings.",
                    "Safetensors maps string parameter names to tensors.",
                    "Pass a standard module state_dict with string keys.",
                    key,
                )
            )
        if not isinstance(value, torch.Tensor):
            raise DataError(
                message(
                    f"PyTorch state_dict entry {key!r} is not a Tensor.",
                    "Only PyTorch tensors can be serialized to weights.safetensors.",
                    "Pass only tensor entries in state_dict.",
                    type(value).__name__,
                )
            )
        if not value.is_floating_point():
            raise DataError(
                message(
                    f"PyTorch state_dict tensor {key!r} has non-floating dtype {value.dtype}.",
                    "Saved model weights must be floating-point tensors.",
                    "Use floating-point parameters and buffers in the PyTorch module.",
                    str(value.dtype),
                )
            )
        cpu_tensor = value.detach().cpu().contiguous()
        if not bool(torch.isfinite(cpu_tensor).all()):
            raise DataError(
                message(
                    f"PyTorch state_dict tensor {key!r} contains NaN or Inf values.",
                    "Non-finite weights cannot produce valid risk predictions.",
                    "Check training stability and learning rate before saving.",
                    key,
                )
            )
        ptr = int(cpu_tensor.data_ptr())
        if ptr in seen_ptrs:
            cpu_tensor = cpu_tensor.clone()
        seen_ptrs.add(int(cpu_tensor.data_ptr()))
        cpu_tensors[key] = cpu_tensor
    return cpu_tensors


def _cross_check_header(
    header: Mapping[str, Any],
    config: TorchModelConfig,
    *,
    source: Path,
) -> None:
    """Ensure ``estimator.json`` summary fields exactly match ``config.json``."""
    mismatches: dict[str, tuple[Any, Any]] = {}

    header_arch = header.get("arch")
    if not isinstance(header_arch, str) or header_arch != config.arch:
        mismatches["arch"] = (header_arch, config.arch)

    header_n_features = header.get("n_features")
    if not is_int(header_n_features) or header_n_features != config.n_features:
        mismatches["n_features"] = (header_n_features, config.n_features)

    header_temporal = header.get("has_temporal_events")
    if not isinstance(header_temporal, bool) or header_temporal is not config.has_temporal_events:
        mismatches["has_temporal_events"] = (header_temporal, config.has_temporal_events)

    if "constant_risk" not in header:
        mismatches["constant_risk"] = ("<missing>", config.constant_risk)
    else:
        header_risk = header["constant_risk"]
        if config.constant_risk is None:
            if header_risk is not None:
                mismatches["constant_risk"] = (header_risk, None)
        elif not is_number(header_risk) or float(header_risk) != config.constant_risk:
            mismatches["constant_risk"] = (header_risk, config.constant_risk)

    if mismatches:
        raise DataError(
            message(
                "The saved PyTorch estimator.json disagrees with config.json.",
                "Header summary fields must match the validated model configuration.",
                "Load an unmodified model directory written by Model.save.",
                {"source": str(source), "mismatches": mismatches},
            )
        )


def save_torch_estimator(
    directory: str | os.PathLike[str],
    *,
    config: TorchModelConfig,
    covariate_ids: NDArray[np.int64],
    state_dict: Mapping[str, Any] | None,
) -> None:
    """Persist a PyTorch estimator using safetensors, JSON, and Parquet without pickle.

    Writes ``covariates.parquet``, ``config.json``, optional ``weights.safetensors``
    (omitted for zero-covariate constant-risk models), and finally ``estimator.json``.
    """
    torch = import_torch()
    st = import_safetensors()
    import pyarrow as pa
    import safetensors

    if not isinstance(config, TorchModelConfig):
        raise DataError(
            message(
                "save_torch_estimator expected a TorchModelConfig instance.",
                "Model configuration must be validated before serialization.",
                "Pass a TorchModelConfig object.",
                type(config).__name__,
            )
        )
    validated = TorchModelConfig.from_dict(config.to_dict())
    ids = _validate_covariate_ids(covariate_ids, validated.n_features)

    if validated.n_features > 0:
        cpu_tensors: dict[str, Any] | None = _prepare_cpu_state_dict(torch, state_dict)
    else:
        if validated.constant_risk is None:
            raise DataError(
                message(
                    "Zero-covariate PyTorch model must specify constant_risk.",
                    "A model without covariates predicts a constant probability.",
                    "Set constant_risk to a finite probability in [0, 1].",
                    validated.constant_risk,
                )
            )
        if state_dict:
            raise DataError(
                message(
                    "Zero-covariate PyTorch model must not provide tensor weights.",
                    "Zero-covariate models do not write weights.safetensors.",
                    "Pass state_dict=None for zero-covariate models.",
                    len(state_dict),
                )
            )
        cpu_tensors = None

    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    write_parquet(
        pa.table({"covariate_id": pa.array(ids, type=pa.int64())}),
        target / "covariates.parquet",
    )
    (target / "config.json").write_text(
        json.dumps(validated.to_dict(), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    if cpu_tensors is not None:
        st.save_file(cpu_tensors, str(target / "weights.safetensors"))
    header = {
        "format": FORMAT_NAME,
        "arch": validated.arch,
        "n_features": int(validated.n_features),
        "has_temporal_events": bool(validated.has_temporal_events),
        "constant_risk": validated.constant_risk,
        "torch_version": str(torch.__version__),
        "safetensors_version": str(safetensors.__version__),
    }
    (target / "estimator.json").write_text(
        json.dumps(header, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _validate_estimator_directory(source: Path) -> None:
    """Validate that ``source`` is a real directory with only expected regular files."""
    try:
        source_stat = os.lstat(source)
    except OSError as error:
        raise DataError(
            message(
                "The PyTorch estimator directory could not be read.",
                f"estimator.json could not be parsed because {source} could not be opened: "
                f"{error}.",
                "Load a model directory written by Model.save.",
                str(source),
            )
        ) from error
    if stat.S_ISLNK(source_stat.st_mode):
        raise DataError(
            message(
                "The saved PyTorch estimator directory cannot be a symlink.",
                f"{source} is a symbolic link rather than a directory.",
                "Load the real model directory written by Model.save.",
                str(source),
            )
        )
    if not stat.S_ISDIR(source_stat.st_mode):
        raise DataError(
            message(
                "The saved PyTorch estimator path is not a directory.",
                f"{source} is not a directory.",
                "Load a model directory written by Model.save.",
                str(source),
            )
        )

    allowed_files = frozenset(
        {"estimator.json", "config.json", "covariates.parquet", "weights.safetensors"}
    )
    symlinks: list[str] = []
    forbidden: list[str] = []
    non_regular: list[str] = []
    unexpected: list[str] = []

    try:
        source_root = source.resolve(strict=True)
        pending: list[Path] = [source]
        while pending:
            current = pending.pop(0)
            with os.scandir(current) as entries:
                for entry in entries:
                    entry_path = Path(entry.path)
                    rel = entry_path.relative_to(source).as_posix()
                    st_mode = entry.stat(follow_symlinks=False).st_mode
                    if stat.S_ISLNK(st_mode):
                        symlinks.append(rel)
                        continue
                    if entry_path.suffix.lower() in _FORBIDDEN_SUFFIXES:
                        forbidden.append(rel)
                    if stat.S_ISDIR(st_mode):
                        unexpected.append(rel)
                        pending.append(entry_path)
                        continue
                    if not stat.S_ISREG(st_mode):
                        non_regular.append(rel)
                        continue
                    resolved = entry_path.resolve(strict=True)
                    if not resolved.is_relative_to(source_root) or (
                        current != source or entry.name not in allowed_files
                    ):
                        if entry_path.suffix.lower() not in _FORBIDDEN_SUFFIXES:
                            unexpected.append(rel)
    except OSError as error:
        raise DataError(
            message(
                "The saved PyTorch estimator directory could not be inspected.",
                f"Inspecting {source} failed: {error}.",
                "Load a readable model directory written by Model.save.",
                str(source),
            )
        ) from error

    if symlinks:
        raise DataError(
            message(
                "The saved PyTorch estimator directory contains forbidden symlinks.",
                "PyTorch model directories must contain only regular data files.",
                "Replace symbolic links with the real files saved by Model.save.",
                sorted(symlinks),
            )
        )
    if forbidden:
        raise DataError(
            message(
                "The saved PyTorch estimator directory contains forbidden pickle or checkpoint "
                "files.",
                "PyTorch models in prognos use data-only JSON, Parquet, and safetensors files.",
                "Remove unexpected pickle or checkpoint files or save the model again.",
                sorted(forbidden),
            )
        )
    if non_regular:
        raise DataError(
            message(
                "The saved PyTorch estimator directory contains non-regular files.",
                "PyTorch model directories must contain only regular files.",
                "Load an unmodified model directory written by Model.save.",
                sorted(non_regular),
            )
        )
    if unexpected:
        raise DataError(
            message(
                "The saved PyTorch estimator directory contains unexpected files or "
                "subdirectories.",
                "PyTorch models in prognos contain only estimator.json, config.json, "
                "covariates.parquet, and optional weights.safetensors.",
                "Remove unexpected files or subdirectories or save the model again.",
                sorted(unexpected),
            )
        )


def load_torch_estimator(
    directory: str | os.PathLike[str],
) -> tuple[TorchModelConfig, NDArray[np.int64], dict[str, Any] | None]:
    """Load and strictly validate a saved PyTorch estimator directory onto CPU.

    Reads only data-only artifacts (``estimator.json``, ``config.json``,
    ``covariates.parquet``, and ``weights.safetensors``) and never executes pickle.
    """
    torch = import_torch()
    st = import_safetensors()
    import pyarrow as pa
    import safetensors

    source = Path(directory)
    _validate_estimator_directory(source)
    try:
        header = json.loads(
            (source / "estimator.json").read_text(encoding="utf-8"),
            parse_constant=_reject_json_constant,
        )
    except (OSError, ValueError) as error:
        raise DataError(
            message(
                "The PyTorch estimator directory could not be read.",
                f"estimator.json could not be parsed: {error}.",
                "Load a model directory written by Model.save.",
                str(source),
            )
        ) from error
    if not isinstance(header, dict):
        raise DataError(
            message(
                "The saved PyTorch header is not a JSON object.",
                "estimator.json must hold a JSON object written by Model.save.",
                "Load an unmodified model directory written by Model.save.",
                type(header).__name__,
            )
        )
    check_format(header, kind="safetensors", version=FORMAT_VERSION, path=source, field="format")

    try:
        raw_config = json.loads(
            (source / "config.json").read_text(encoding="utf-8"),
            parse_constant=_reject_json_constant,
        )
    except (OSError, ValueError) as error:
        raise DataError(
            message(
                "The saved PyTorch config.json could not be read.",
                f"config.json could not be parsed: {error}.",
                "Copy the whole saved model directory together.",
                str(source),
            )
        ) from error
    config = TorchModelConfig.from_dict(raw_config)
    _cross_check_header(header, config, source=source)

    try:
        covariates = read_parquet(source / "covariates.parquet")
        if "covariate_id" not in covariates.column_names:
            raise ValueError("covariates.parquet is missing the covariate_id column")
        if covariates.num_rows != config.n_features:
            raise ValueError(
                f"covariates.parquet has {covariates.num_rows} rows; expected {config.n_features}"
            )
        id_col = covariates.column("covariate_id")
        if id_col.null_count:
            raise ValueError("covariate_id column contains missing values")
        if not pa.types.is_integer(id_col.type):
            raise TypeError("covariate_id column must contain integers")
        ids = np.asarray(
            id_col.cast(pa.int64(), safe=True).to_numpy(zero_copy_only=False),
            dtype=np.int64,
        )
        if np.unique(ids).size != ids.size:
            raise ValueError("covariate_id column contains duplicate ids")
    except (OSError, KeyError, TypeError, ValueError, DataError, pa.ArrowInvalid) as error:
        raise DataError(
            message(
                "The saved PyTorch covariates do not match estimator.json.",
                f"Reading covariates.parquet failed: {error}.",
                "Copy the whole saved model directory together.",
                str(source),
            )
        ) from error

    if config.n_features == 0:
        if config.constant_risk is None:
            raise DataError(
                message(
                    "The saved zero-covariate PyTorch model is missing constant_risk.",
                    "A zero-covariate model must record a finite probability in [0, 1].",
                    "Save the model again with Model.save.",
                    str(source),
                )
            )
        if (source / "weights.safetensors").exists():
            raise DataError(
                message(
                    "The saved zero-covariate PyTorch model contains unexpected "
                    "weights.safetensors.",
                    "A zero-covariate model stores only constant_risk and must not include "
                    "weights.",
                    "Save the model again with Model.save.",
                    str(source / "weights.safetensors"),
                )
            )
        return config, ids, None

    weights_path = source / "weights.safetensors"
    if not weights_path.is_file():
        raise DataError(
            message(
                "The saved PyTorch directory has no weights.safetensors file.",
                "Model weights must be stored as a regular safetensors file.",
                "Copy the whole saved model directory together.",
                str(weights_path),
            )
        )
    safetensor_error = getattr(safetensors, "SafetensorError", RuntimeError)
    try:
        state_dict = st.load_file(str(weights_path), device="cpu")
    except (safetensor_error, RuntimeError, OSError, ValueError) as error:
        raise DataError(
            message(
                "The saved PyTorch weights.safetensors could not be loaded.",
                f"safetensors raised {type(error).__name__}: {error}",
                "Save the model again with Model.save and copy the whole directory.",
                str(weights_path),
            )
        ) from error
    if not isinstance(state_dict, dict) or not state_dict:
        raise DataError(
            message(
                "The saved PyTorch weights.safetensors archive is empty.",
                "A model with covariates must store its parameter tensors.",
                "Save the model again with Model.save.",
                str(weights_path),
            )
        )
    for key, tensor in state_dict.items():
        if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point():
            dtype_desc = getattr(tensor, "dtype", type(tensor).__name__)
            raise DataError(
                message(
                    f"The saved PyTorch tensor {key!r} has an invalid dtype {dtype_desc}.",
                    "Every saved model weight tensor must be floating-point.",
                    "Load an unmodified model directory written by Model.save.",
                    {"key": key, "dtype": str(dtype_desc)},
                )
            )
        if not bool(torch.isfinite(tensor).all()):
            raise DataError(
                message(
                    f"The saved PyTorch tensor {key!r} contains NaN or Inf values.",
                    "Corrupted or non-finite weights cannot be loaded safely.",
                    "Load an unmodified model directory written by Model.save.",
                    {"source": str(weights_path), "key": key},
                )
            )
    return config, ids, state_dict


def validate_and_load_state_dict(
    module: Any,
    state_dict: Mapping[str, Any],
    *,
    source: Path,
) -> None:
    """Strictly verify tensor keys, dtypes, finiteness, and shapes before loading into ``module``.

    Raises `DataError` before mutating ``module`` if any key or tensor shape disagrees.
    """
    torch = import_torch()
    if not isinstance(state_dict, Mapping):
        raise DataError(
            message(
                "The loaded PyTorch state_dict is not a mapping.",
                "Model weights must map parameter names to tensors.",
                "Load weights using load_torch_estimator.",
                type(state_dict).__name__,
            )
        )
    expected_state = module.state_dict()
    expected_keys = set(expected_state)
    actual_keys = set(state_dict)
    missing = sorted(expected_keys - actual_keys)
    unexpected = sorted(actual_keys - expected_keys)
    if missing or unexpected:
        raise DataError(
            message(
                "The saved PyTorch weights do not match the reconstructed module keys.",
                "Every expected parameter must be present with no extra keys.",
                "Load an unmodified model directory written by this version of prognos.",
                {"source": str(source), "missing": missing, "unexpected": unexpected},
            )
        )
    for key, expected_tensor in expected_state.items():
        actual_tensor = state_dict[key]
        if not isinstance(actual_tensor, torch.Tensor) or not actual_tensor.is_floating_point():
            dtype_desc = getattr(actual_tensor, "dtype", type(actual_tensor).__name__)
            raise DataError(
                message(
                    f"The saved PyTorch weight {key!r} is not a floating-point tensor.",
                    "Module parameters must be loaded from floating-point tensors.",
                    "Load an unmodified model directory written by Model.save.",
                    {"source": str(source), "key": key, "dtype": str(dtype_desc)},
                )
            )
        if not bool(torch.isfinite(actual_tensor).all()):
            raise DataError(
                message(
                    f"The saved PyTorch weight {key!r} contains NaN or Inf values.",
                    "Non-finite weights cannot be loaded into a model.",
                    "Load an unmodified model directory written by Model.save.",
                    {"source": str(source), "key": key},
                )
            )
        expected_shape = tuple(expected_tensor.shape)
        actual_shape = tuple(actual_tensor.shape)
        if actual_shape != expected_shape:
            raise DataError(
                message(
                    f"The saved PyTorch weight {key!r} has the wrong tensor shape.",
                    f"Expected shape {expected_shape}, found {actual_shape}.",
                    "Load an unmodified model directory written by Model.save.",
                    {
                        "source": str(source),
                        "key": key,
                        "expected": expected_shape,
                        "actual": actual_shape,
                    },
                )
            )
    try:
        module.load_state_dict(dict(state_dict), strict=True)
    except (RuntimeError, TypeError, ValueError) as error:
        raise DataError(
            message(
                "The saved PyTorch weights could not be loaded into the module.",
                f"PyTorch raised {type(error).__name__}: {error}",
                "Load an unmodified model directory written by Model.save.",
                str(source),
            )
        ) from error
