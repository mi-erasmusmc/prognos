"""Shared types, validation, loss protocol, and optional imports for PyTorch models."""

from __future__ import annotations

import contextlib
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol

import numpy as np

from prognos._errors import (
    DataError,
    MissingDependencyError,
    SpecError,
    is_int,
    is_number,
    message,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from prognos.extend import Features

__all__ = [
    "FORMAT_NAME",
    "FORMAT_VERSION",
    "ArchName",
    "BinaryLogLoss",
    "LossFunction",
    "TokenBatch",
    "TorchModelConfig",
    "check_finite_features",
    "covariate_ids_of",
    "import_safetensors",
    "import_torch",
    "resolve_device",
]

FORMAT_VERSION: tuple[int, int] = (1, 0)
FORMAT_NAME: str = "prognos.safetensors/{}.{}".format(*FORMAT_VERSION)

ArchName = Literal["mlp", "resnet", "transformer"]

_TORCH_THREADS_CAPPED = False

_ARCH_INT_FIELDS: dict[ArchName, tuple[str, ...]] = {
    "mlp": ("layers", "hidden_size", "embedding_size"),
    "resnet": ("blocks", "hidden_size", "hidden_factor", "embedding_size"),
    "transformer": ("blocks", "token_size", "heads", "max_events"),
}

_ARCH_DROPOUT_FIELDS: dict[ArchName, tuple[str, ...]] = {
    "mlp": ("dropout",),
    "resnet": ("residual_dropout", "hidden_dropout"),
    "transformer": ("attention_dropout", "feedforward_dropout"),
}

_EXPECTED_CONFIG_KEYS = frozenset(
    {"arch", "n_features", "params", "batch_size", "device", "has_temporal_events", "constant_risk"}
)


def import_torch() -> Any:
    """Import and return `torch`, raising MissingDependencyError if absent."""
    global _TORCH_THREADS_CAPPED
    try:
        import torch
    except ImportError as error:
        raise MissingDependencyError(
            message(
                "The PyTorch package is not installed.",
                "MLP, ResNet and Transformer need PyTorch and safetensors.",
                'Install them with: pip install "prognos[torch]".',
                "import torch",
            )
        ) from error
    if "PYTEST_XDIST_WORKER" in os.environ and not _TORCH_THREADS_CAPPED:
        with contextlib.suppress(RuntimeError):
            torch.set_num_threads(1)
        _TORCH_THREADS_CAPPED = True
    return torch


def import_safetensors() -> Any:
    """Import and return `safetensors.torch`, raising MissingDependencyError if absent."""
    try:
        import safetensors  # noqa: F401
        import safetensors.torch as safetensors_torch
    except ImportError as error:
        raise MissingDependencyError(
            message(
                "The safetensors package is not installed.",
                "PyTorch models are persisted as safetensors weights without pickle.",
                'Install it with: pip install "prognos[torch]".',
                "import safetensors.torch",
            )
        ) from error
    return safetensors_torch


def resolve_device(device: str) -> Any:
    """Resolve and verify a PyTorch target device without silent fallback on explicit request."""
    if not isinstance(device, str) or not device:
        raise SpecError(
            message(
                "Torch device must be a non-empty PyTorch device name or 'auto'.",
                "The device setting controls where training and inference execute.",
                "Pass a device such as 'cpu', 'cuda:0', or 'auto'.",
                device,
            )
        )
    torch = import_torch()
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    try:
        parsed = torch.device(device)
    except (RuntimeError, TypeError, ValueError) as error:
        raise SpecError(
            message(
                f"Invalid PyTorch device {device!r}: {error}",
                "The device string could not be parsed by PyTorch.",
                "Pass 'auto', 'cpu', 'cuda', 'cuda:<index>', or 'mps'.",
                device,
            )
        ) from error

    if parsed.type == "cuda":
        if not torch.cuda.is_available():
            raise DataError(
                message(
                    f"PyTorch device {device!r} was requested, but CUDA is not available.",
                    "No compatible CUDA GPU runtime was detected in this environment.",
                    "Pass device='cpu' or device='auto', or run on a machine with CUDA.",
                    device,
                )
            )
        count = int(torch.cuda.device_count())
        if parsed.index is not None and (parsed.index < 0 or parsed.index >= count):
            raise DataError(
                message(
                    f"CUDA device index {parsed.index} is out of range "
                    f"({count} device(s) available).",
                    "Requested CUDA device does not exist.",
                    "Pass a valid CUDA index or device='auto'.",
                    device,
                )
            )
    elif parsed.type == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is None or not mps.is_available():
            raise DataError(
                message(
                    f"PyTorch device {device!r} was requested, but MPS is not available.",
                    "Apple Metal Performance Shaders are unavailable in this environment.",
                    "Pass device='cpu' or device='auto'.",
                    device,
                )
            )
    return parsed


def covariate_ids_of(features: Features) -> NDArray[np.int64]:
    """Return int64 covariate ids from ``features.reference`` in column order."""
    return np.asarray(
        features.reference.column("covariate_id").to_numpy(zero_copy_only=False),
        dtype=np.int64,
    )


def check_finite_features(features: Features) -> None:
    """Raise DataError if sparse values or attached events contain NaN or Inf."""
    matrix = features.to_csr()
    has_bad_csr = bool(matrix.data.size and not np.all(np.isfinite(matrix.data)))
    events = getattr(features, "_events", None)
    has_bad_events = bool(
        events is not None and events.data.size and not np.all(np.isfinite(events.data))
    )
    if has_bad_csr or has_bad_events:
        raise DataError(
            message(
                "The covariates contain an infinite or NaN value.",
                "Neural networks require finite input values.",
                "Impute, clip, or remove non-finite values before fitting or predicting.",
                "non-finite",
            )
        )


@dataclass(frozen=True, slots=True)
class TokenBatch:
    """One padded batch of covariate tokens and optional dated event offsets."""

    feature_ids: Any
    feature_values: Any
    mask: Any
    day_offsets: Any | None
    has_time: Any | None
    lengths: Any

    def to(self, device: Any) -> TokenBatch:
        """Move all tensors in this batch to ``device`` and return a new batch."""
        return TokenBatch(
            feature_ids=self.feature_ids.to(device),
            feature_values=self.feature_values.to(device),
            mask=self.mask.to(device),
            day_offsets=None if self.day_offsets is None else self.day_offsets.to(device),
            has_time=None if self.has_time is None else self.has_time.to(device),
            lengths=self.lengths.to(device),
        )


class LossFunction(Protocol):
    """Loss and link contract isolating the training loop from the outcome type."""

    def compute(self, logits: Any, targets: Any) -> Any:
        """Compute scalar mean-reduced loss tensor from ``logits`` and ``targets``."""
        ...

    def predict_risk(self, logits: Any) -> Any:
        """Map raw ``logits`` to predicted probabilities in ``[0, 1]``."""
        ...

    def initial_bias(self, outcome: NDArray[np.bool_]) -> float:
        """Compute the initial scalar bias for the output layer from outcomes."""
        ...


class BinaryLogLoss:
    """Binary cross-entropy loss with logit link, averaged across each batch."""

    def compute(self, logits: Any, targets: Any) -> Any:
        """Return mean BCEWithLogitsLoss over the batch."""
        torch = import_torch()
        criterion = torch.nn.BCEWithLogitsLoss(reduction="mean")
        flat_logits = logits.reshape(-1)
        flat_targets = targets.to(dtype=flat_logits.dtype).reshape(-1)
        return criterion(flat_logits, flat_targets)

    def predict_risk(self, logits: Any) -> Any:
        """Return sigmoid probabilities from ``logits``."""
        torch = import_torch()
        return torch.sigmoid(logits.reshape(-1))

    def initial_bias(self, outcome: NDArray[np.bool_]) -> float:
        """Return clipped log-odds of the training outcome prevalence."""
        prevalence = float(np.clip(np.mean(outcome), 1e-6, 1.0 - 1e-6))
        return math.log(prevalence / (1.0 - prevalence))


@dataclass(frozen=True, slots=True, kw_only=True)
class TorchModelConfig:
    """Validated JSON-serializable architecture and runtime configuration."""

    arch: ArchName
    n_features: int
    params: Mapping[str, Any]
    batch_size: int
    device: str
    has_temporal_events: bool
    constant_risk: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain JSON-safe dictionary."""
        return {
            "arch": self.arch,
            "n_features": int(self.n_features),
            "params": dict(self.params),
            "batch_size": int(self.batch_size),
            "device": str(self.device),
            "has_temporal_events": bool(self.has_temporal_events),
            "constant_risk": self.constant_risk,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> TorchModelConfig:
        """Validate and reconstruct a `TorchModelConfig` from parsed JSON."""
        if not isinstance(raw, Mapping):
            raise DataError(
                message(
                    "The saved PyTorch model config is not a JSON object.",
                    "config.json must hold a mapping of architecture and training parameters.",
                    "Load an unmodified model directory written by Model.save.",
                    type(raw).__name__,
                )
            )
        unknown = set(raw) - _EXPECTED_CONFIG_KEYS
        missing = {
            "arch",
            "n_features",
            "params",
            "batch_size",
            "device",
            "has_temporal_events",
        } - set(raw)
        if unknown or missing:
            raise DataError(
                message(
                    "The saved PyTorch config.json has unexpected or missing keys.",
                    "Every saved config must carry the exact architecture configuration fields.",
                    "Load an unmodified model directory written by Model.save.",
                    {"unknown": sorted(unknown), "missing": sorted(missing)},
                )
            )
        arch = raw["arch"]
        if arch not in ("mlp", "resnet", "transformer"):
            raise DataError(
                message(
                    f"Unknown PyTorch model architecture {arch!r}.",
                    "Supported architectures are 'mlp', 'resnet', and 'transformer'.",
                    "Load an unmodified model directory written by this version of prognos.",
                    arch,
                )
            )
        n_features = raw["n_features"]
        if not is_int(n_features) or int(n_features) < 0:
            raise DataError(
                message(
                    "Saved PyTorch config.json has an invalid n_features count.",
                    "n_features must be a whole number >= 0.",
                    "Load an unmodified model directory written by Model.save.",
                    n_features,
                )
            )
        batch_size = raw["batch_size"]
        if not is_int(batch_size) or int(batch_size) < 1:
            raise DataError(
                message(
                    "Saved PyTorch config.json has an invalid batch_size.",
                    "batch_size must be a whole number >= 1.",
                    "Load an unmodified model directory written by Model.save.",
                    batch_size,
                )
            )
        device = raw["device"]
        if not isinstance(device, str) or not device:
            raise DataError(
                message(
                    "Saved PyTorch config.json has an invalid device string.",
                    "device must be a non-empty PyTorch device name or 'auto'.",
                    "Load an unmodified model directory written by Model.save.",
                    device,
                )
            )
        has_temporal_events = raw["has_temporal_events"]
        if not isinstance(has_temporal_events, bool):
            raise DataError(
                message(
                    "Saved PyTorch config.json has a non-boolean has_temporal_events flag.",
                    "has_temporal_events must be true or false.",
                    "Load an unmodified model directory written by Model.save.",
                    has_temporal_events,
                )
            )
        constant_risk_raw = raw.get("constant_risk")
        n_feat = int(n_features)
        if n_feat == 0:
            if (
                not isinstance(constant_risk_raw, (int, float))
                or not is_number(constant_risk_raw)
                or float(constant_risk_raw) < 0.0
                or float(constant_risk_raw) > 1.0
            ):
                raise DataError(
                    message(
                        "Saved zero-covariate PyTorch model has an invalid constant_risk.",
                        "A zero-covariate model must record a finite probability in [0, 1].",
                        "Load an unmodified model directory written by Model.save.",
                        constant_risk_raw,
                    )
                )
            constant_risk: float | None = float(constant_risk_raw)
        elif constant_risk_raw is not None:
            raise DataError(
                message(
                    "Saved PyTorch model sets constant_risk despite having covariates.",
                    "Only zero-covariate models have a constant_risk.",
                    "Load an unmodified model directory written by Model.save.",
                    constant_risk_raw,
                )
            )
        else:
            constant_risk = None

        raw_params = raw["params"]
        if not isinstance(raw_params, Mapping):
            raise DataError(
                message(
                    "Saved PyTorch config.json params must be a JSON object.",
                    "params holds concrete architecture hyperparameters.",
                    "Load an unmodified model directory written by Model.save.",
                    type(raw_params).__name__,
                )
            )
        validated_params = _validate_arch_params(arch, raw_params)
        return cls(
            arch=arch,
            n_features=n_feat,
            params=validated_params,
            batch_size=int(batch_size),
            device=device,
            has_temporal_events=has_temporal_events,
            constant_risk=constant_risk,
        )


def _validate_arch_params(arch: ArchName, raw_params: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize concrete architecture parameter values for ``arch``."""
    int_keys = _ARCH_INT_FIELDS[arch]
    float_keys = _ARCH_DROPOUT_FIELDS[arch]
    expected = set(int_keys) | set(float_keys)
    if set(raw_params) != expected:
        raise DataError(
            message(
                f"Saved PyTorch {arch} params do not match the expected fields.",
                f"Expected keys {sorted(expected)}, got {sorted(raw_params)}.",
                "Load an unmodified model directory written by Model.save.",
                sorted(raw_params),
            )
        )
    out: dict[str, Any] = {}
    for key in int_keys:
        val = raw_params[key]
        if not is_int(val) or int(val) < 1:
            raise DataError(
                message(
                    f"Saved PyTorch parameter {arch}.{key} must be a whole number >= 1.",
                    "Invalid count parameter in saved config.json.",
                    "Load an unmodified model directory written by Model.save.",
                    val,
                )
            )
        out[key] = int(val)
    for key in float_keys:
        val = raw_params[key]
        if not is_number(val) or float(val) < 0.0 or float(val) >= 1.0:
            raise DataError(
                message(
                    f"Saved PyTorch parameter {arch}.{key} must be in [0.0, 1.0).",
                    "Invalid dropout probability in saved config.json.",
                    "Load an unmodified model directory written by Model.save.",
                    val,
                )
            )
        out[key] = float(val)
    if arch == "transformer" and out["token_size"] % out["heads"] != 0:
        raise DataError(
            message(
                "Saved Transformer config has token_size not divisible by heads.",
                "Each attention head takes an equal share of token_size.",
                "Load an unmodified model directory written by Model.save.",
                {"token_size": out["token_size"], "heads": out["heads"]},
            )
        )
    return out
