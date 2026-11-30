"""PyTorch neural network backend: fitting, inference, and portable safetensors persistence."""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from prognos._backends._torch_types import (
    ArchName,
    BinaryLogLoss,
    LossFunction,
    TorchModelConfig,
    check_finite_features,
    covariate_ids_of,
    import_torch,
    resolve_device,
)
from prognos._backends.torch_data import TokenDataset, iter_batches
from prognos._backends.torch_io import (
    load_torch_estimator,
    save_torch_estimator,
    validate_and_load_state_dict,
)
from prognos._backends.torch_models import build_network, predict_batches, train_network
from prognos._errors import DataError, SpecError, message
from prognos._seeds import derive_seed
from prognos._tuning import Search
from prognos.extend import Features, FittedEstimator, TrainingData

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from prognos._backends._torch_types import TokenBatch
    from prognos.models import _TorchEstimator

__all__ = ["TorchFitted", "fit_torch", "load_torch"]


def _spec_arch_and_params(spec: _TorchEstimator) -> tuple[ArchName, dict[str, Any]]:
    """Verify no unresolved ``Search`` fields remain and extract architecture config."""
    from prognos.models import MLP, ResNet, Transformer

    owner = type(spec).__name__
    for field in dataclasses.fields(spec):
        value = getattr(spec, field.name)
        if isinstance(value, Search):
            raise SpecError(
                message(
                    f"{owner}.{field.name} is still a Search at fit time.",
                    "An estimator must have concrete hyperparameter values when fit() runs.",
                    "Tune via fit() / develop() / cross_validate(), or pass a single value.",
                    value,
                )
            )
    if isinstance(spec, MLP):
        assert not isinstance(spec.layers, Search)
        assert not isinstance(spec.hidden_size, Search)
        assert not isinstance(spec.embedding_size, Search)
        assert not isinstance(spec.dropout, Search)
        return "mlp", {
            "layers": int(spec.layers),
            "hidden_size": int(spec.hidden_size),
            "embedding_size": int(spec.embedding_size),
            "dropout": float(spec.dropout),
        }
    if isinstance(spec, ResNet):
        assert not isinstance(spec.blocks, Search)
        assert not isinstance(spec.hidden_size, Search)
        assert not isinstance(spec.hidden_factor, Search)
        assert not isinstance(spec.embedding_size, Search)
        assert not isinstance(spec.residual_dropout, Search)
        assert not isinstance(spec.hidden_dropout, Search)
        return "resnet", {
            "blocks": int(spec.blocks),
            "hidden_size": int(spec.hidden_size),
            "hidden_factor": int(spec.hidden_factor),
            "embedding_size": int(spec.embedding_size),
            "residual_dropout": float(spec.residual_dropout),
            "hidden_dropout": float(spec.hidden_dropout),
        }
    if isinstance(spec, Transformer):
        assert not isinstance(spec.blocks, Search)
        assert not isinstance(spec.token_size, Search)
        assert not isinstance(spec.heads, Search)
        assert not isinstance(spec.attention_dropout, Search)
        assert not isinstance(spec.feedforward_dropout, Search)
        assert not isinstance(spec.max_events, Search)
        return "transformer", {
            "blocks": int(spec.blocks),
            "token_size": int(spec.token_size),
            "heads": int(spec.heads),
            "attention_dropout": float(spec.attention_dropout),
            "feedforward_dropout": float(spec.feedforward_dropout),
            "max_events": int(spec.max_events),
        }
    raise SpecError(
        message(
            f"Unsupported PyTorch estimator {owner}.",
            "Only MLP, ResNet and Transformer are supported by the PyTorch backend.",
            "Use MLP, ResNet or Transformer.",
            owner,
        )
    )


class TorchFitted(FittedEstimator):
    """Fitted state of a PyTorch neural network (``MLP``, ``ResNet``, or ``Transformer``)."""

    __slots__ = (
        "_best_rounds",
        "_config",
        "_constant_risk",
        "_covariate_ids",
        "_loss_fn",
        "_module",
        "_runtime_device",
    )

    def __init__(
        self,
        *,
        module: Any | None,
        config: TorchModelConfig,
        covariate_ids: Sequence[int] | NDArray[np.int64],
        runtime_device: Any,
        best_rounds: int | None = None,
        constant_risk: float | None = None,
        loss_fn: LossFunction | None = None,
    ) -> None:
        self._module = module
        self._config = config
        self._covariate_ids = np.asarray(covariate_ids, dtype=np.int64)
        self._covariate_ids.flags.writeable = False
        self._runtime_device = runtime_device
        self._best_rounds = best_rounds
        self._constant_risk = constant_risk
        self._loss_fn: LossFunction = BinaryLogLoss() if loss_fn is None else loss_fn

    @property
    def best_rounds(self) -> int | None:
        """Best epoch chosen by early stopping on the validation set, if any."""
        return self._best_rounds

    @property
    def config(self) -> TorchModelConfig:
        """Validated architecture and runtime configuration."""
        return self._config

    @property
    def device(self) -> Any:
        """PyTorch device currently used for inference."""
        return self._runtime_device

    def predict_risk(
        self, features: Features, *, horizons: Sequence[int] | None = None
    ) -> NDArray[np.float64]:
        """Return predicted outcome probabilities for each row of ``features``."""
        expected = self._covariate_ids.size
        got = features.shape[1]
        if got != expected:
            raise DataError(
                message(
                    f"PyTorch model ({self._config.arch}) expected {expected} covariates "
                    f"and got {got}.",
                    "The prediction features must have the same columns, in order, as training.",
                    "Pass features produced by the model's preprocessing, "
                    "or call predict(model, data).",
                    got,
                )
            )
        got_ids = covariate_ids_of(features)
        if not np.array_equal(got_ids, self._covariate_ids):
            raise DataError(
                message(
                    f"PyTorch model ({self._config.arch}) received covariates that do not match "
                    "training order or ids.",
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
        if self._constant_risk is not None:
            return np.full(features.n_rows, self._constant_risk, dtype=np.float64)

        assert self._module is not None
        check_finite_features(features)
        temporal = self._config.arch == "transformer" and self._config.has_temporal_events
        max_events = int(self._config.params["max_events"]) if temporal else None
        dataset = TokenDataset(features, temporal=temporal, max_events=max_events)
        batches = iter_batches(
            dataset,
            batch_size=self._config.batch_size,
            targets=None,
            shuffle=False,
            seed=0,
        )
        return predict_batches(
            self._module,
            batches,
            self._loss_fn,
            device=self._runtime_device,
        )

    def save(self, directory: str | os.PathLike[str]) -> None:
        """Write weights, config, and covariate ids in safetensors/JSON/Parquet without pickle."""
        state_dict = (
            None
            if self._module is None
            else {key: tensor.detach().cpu() for key, tensor in self._module.state_dict().items()}
        )
        save_torch_estimator(
            directory,
            config=self._config,
            covariate_ids=self._covariate_ids,
            state_dict=state_dict,
        )


def fit_torch(spec: _TorchEstimator, training: TrainingData) -> TorchFitted:
    """Fit an `MLP`, `ResNet`, or `Transformer` on sparse covariates.

    When ``training.validation`` has rows (during cross-validation), runs early stopping
    and records ``best_rounds`` on the returned `TorchFitted`.
    """
    arch, params = _spec_arch_and_params(spec)
    assert not isinstance(spec.batch_size, Search)
    assert not isinstance(spec.learning_rate, Search)
    assert not isinstance(spec.weight_decay, Search)

    owner = type(spec).__name__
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
                f"{owner} needs both outcomes and non-outcomes in training.",
                "A binary model cannot distinguish classes when every row has the same outcome.",
                "Check the target cohort, outcome cohort, time-at-risk, or fold size.",
                {"n": int(training.outcome.size), "outcomes": int(training.outcome.sum())},
            )
        )
    check_finite_features(training.features)
    covariate_ids = covariate_ids_of(training.features)

    if training.validation is not None:
        val = training.validation
        if val.outcome.shape != (val.features.n_rows,):
            raise DataError(
                message(
                    "The validation outcome and covariates have different numbers of rows.",
                    "Each validation row needs one outcome.",
                    "Pass validation outcomes matching training.validation.features.",
                    (val.outcome.shape, val.features.n_rows),
                )
            )
        if val.features.shape[1] != training.features.shape[1] or not np.array_equal(
            covariate_ids_of(val.features), covariate_ids
        ):
            raise DataError(
                message(
                    "The validation covariates do not match the training covariates.",
                    "Early-stopping validation features must have the same columns and order.",
                    "Apply the same fitted preprocessing to training and validation rows.",
                    (val.features.shape[1], training.features.shape[1]),
                )
            )
        check_finite_features(val.features)

    torch = import_torch()
    runtime_device = resolve_device(spec.device)
    batch_size = int(spec.batch_size)
    n_features = int(covariate_ids.size)

    if n_features == 0:
        has_val = training.validation is not None and training.validation.features.n_rows > 0
        constant_risk = float(np.mean(training.outcome))
        config = TorchModelConfig(
            arch=arch,
            n_features=0,
            params=params,
            batch_size=batch_size,
            device=str(spec.device),
            has_temporal_events=False,
            constant_risk=constant_risk,
        )
        return TorchFitted(
            module=None,
            config=config,
            covariate_ids=covariate_ids,
            runtime_device=runtime_device,
            best_rounds=1 if has_val else None,
            constant_risk=constant_risk,
        )

    temporal = arch == "transformer"
    max_events = int(params["max_events"]) if temporal else None
    train_ds = TokenDataset(training.features, temporal=temporal, max_events=max_events)
    config = TorchModelConfig(
        arch=arch,
        n_features=n_features,
        params=params,
        batch_size=batch_size,
        device=str(spec.device),
        has_temporal_events=train_ds.has_temporal_events,
        constant_risk=None,
    )
    loss_fn = BinaryLogLoss()

    seed = int(training.seed)
    torch.manual_seed(seed)
    if runtime_device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    module = build_network(config, initial_bias=loss_fn.initial_bias(training.outcome))

    train_outcome = training.outcome
    epoch_counter = [0]

    def train_batches_fn() -> Iterator[tuple[TokenBatch, Any]]:
        epoch_seed = derive_seed(seed, f"epoch.{epoch_counter[0]}")
        epoch_counter[0] += 1
        return iter_batches(
            train_ds,
            batch_size=batch_size,
            targets=train_outcome,
            shuffle=True,
            seed=epoch_seed,
        )

    val_batches_fn: Callable[[], Iterable[tuple[TokenBatch, Any]]] | None = None
    if training.validation is not None and training.validation.features.n_rows > 0:
        val_ds = TokenDataset(
            training.validation.features,
            temporal=temporal,
            max_events=max_events,
        )
        val_outcome = training.validation.outcome

        def _val_batches() -> Iterator[tuple[TokenBatch, Any]]:
            return iter_batches(
                val_ds,
                batch_size=batch_size,
                targets=val_outcome,
                shuffle=False,
                seed=0,
            )

        val_batches_fn = _val_batches

    learning_rate: float | Literal["auto"] = (
        "auto" if spec.learning_rate == "auto" else float(spec.learning_rate)
    )
    result = train_network(
        module,
        train_batches_fn=train_batches_fn,
        val_batches_fn=val_batches_fn,
        loss_fn=loss_fn,
        epochs=int(spec.epochs),
        learning_rate=learning_rate,
        weight_decay=float(spec.weight_decay),
        patience=int(spec.patience),
        device=runtime_device,
        seed=seed,
    )
    module.load_state_dict(result.state_dict, strict=True)
    module.to(runtime_device)
    module.eval()

    return TorchFitted(
        module=module,
        config=config,
        covariate_ids=covariate_ids,
        runtime_device=runtime_device,
        best_rounds=int(result.best_epoch) if val_batches_fn is not None else None,
        constant_risk=None,
        loss_fn=loss_fn,
    )


def load_torch(
    directory: str | os.PathLike[str],
    *,
    expected_arch: ArchName | None = None,
) -> TorchFitted:
    """Rebuild a `TorchFitted` from safetensors/JSON/Parquet onto CPU by default."""
    torch = import_torch()
    source = Path(directory)
    config, covariate_ids, state_dict = load_torch_estimator(source)
    if expected_arch is not None and config.arch != expected_arch:
        raise DataError(
            message(
                f"The saved PyTorch weights use architecture {config.arch!r}, "
                f"not {expected_arch!r}.",
                "The fitted estimator state must match the estimator specification.",
                "Load the matching model directory, or save the model again.",
                {"expected": expected_arch, "found": config.arch},
            )
        )
    runtime_device = torch.device("cpu")
    if config.n_features == 0:
        return TorchFitted(
            module=None,
            config=config,
            covariate_ids=covariate_ids,
            runtime_device=runtime_device,
            best_rounds=None,
            constant_risk=config.constant_risk,
        )
    assert state_dict is not None
    module = build_network(config, initial_bias=0.0)
    validate_and_load_state_dict(module, state_dict, source=source)
    module.to(runtime_device)
    module.eval()
    return TorchFitted(
        module=module,
        config=config,
        covariate_ids=covariate_ids,
        runtime_device=runtime_device,
        best_rounds=None,
        constant_risk=None,
    )
