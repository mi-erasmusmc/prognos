"""PyTorch neural network architectures, LR range test, training loop, and inference."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from prognos._backends._torch_types import (
    LossFunction,
    TokenBatch,
    TorchModelConfig,
    import_torch,
)
from prognos._errors import DataError, SpecError, is_int, is_number, message
from prognos._progress import progress_scope

if TYPE_CHECKING:
    from numpy.typing import NDArray

__all__ = [
    "TrainResult",
    "build_network",
    "lr_range_test",
    "predict_batches",
    "train_network",
]

_DEFAULT_LR_FALLBACK: float = 1e-3
_LR_MIN_CLAMP: float = 1e-5
_LR_MAX_CLAMP: float = 1e-1
_GRAD_CLIP_NORM: float = 5.0
_EARLY_STOP_TOLERANCE: float = 1e-6


@dataclass(frozen=True, slots=True)
class TrainResult:
    """Artifacts and diagnostics produced by `train_network`."""

    state_dict: dict[str, Any]
    best_epoch: int
    learning_rate: float
    train_losses: tuple[float, ...]
    val_losses: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class _TorchModuleClasses:
    """Container of lazily defined `torch.nn.Module` subclasses."""

    token_embedding: type[Any]
    sinusoidal_time_encoding: type[Any]
    masked_mean_pool: type[Any]
    mlp_net: type[Any]
    resnet_net: type[Any]
    transformer_net: type[Any]


@functools.lru_cache(maxsize=1)
def _torch_classes() -> _TorchModuleClasses:
    """Import PyTorch lazily and define all neural network module classes once."""
    torch = import_torch()
    nn = torch.nn
    functional = torch.nn.functional

    class _TokenEmbedding(nn.Module):
        """Embed 1-based covariate ids and scale each embedding by its covariate value."""

        def __init__(self, n_features: int, embedding_size: int) -> None:
            super().__init__()
            self.embedding = nn.Embedding(n_features + 1, embedding_size, padding_idx=0)
            with torch.no_grad():
                self.embedding.weight[0].zero_()

        def forward(self, feature_ids: Any, feature_values: Any) -> Any:
            """Return value-scaled token embeddings of shape ``(B, L, embedding_size)``."""
            emb = self.embedding(feature_ids)
            scale = feature_values.to(dtype=emb.dtype).unsqueeze(-1)
            return emb * scale

    class _SinusoidalTimeEncoding(nn.Module):
        """Continuous sinusoidal time encoding computed dynamically from raw day offsets."""

        def __init__(self, token_size: int) -> None:
            super().__init__()
            self.token_size = int(token_size)
            self.n_cos = self.token_size // 2
            even_indices = torch.arange(0, self.token_size, 2, dtype=torch.float32)
            div_term = torch.exp(even_indices * (-math.log(10000.0) / float(self.token_size)))
            self.register_buffer("div_term", div_term, persistent=False)

        def forward(self, day_offsets: Any, has_time: Any, *, dtype: Any) -> Any:
            """Return sinusoidal encodings masked to zero wherever ``has_time`` is False."""
            mask = has_time.to(dtype=torch.bool)
            zero_offsets = torch.zeros_like(day_offsets)
            t = torch.where(mask, -day_offsets, zero_offsets).to(dtype=dtype)
            div = self.div_term.to(device=t.device, dtype=dtype)
            pe = torch.zeros((*t.shape, self.token_size), dtype=dtype, device=t.device)
            pe[..., 0::2] = torch.sin(t.unsqueeze(-1) * div)
            if self.n_cos > 0:
                pe[..., 1::2] = torch.cos(t.unsqueeze(-1) * div[: self.n_cos])
            return torch.where(mask.unsqueeze(-1), pe, torch.zeros_like(pe))

    class _MaskedMeanPool(nn.Module):
        """Mean-pool token embeddings over valid tokens, returning zeros for empty rows."""

        def forward(self, emb: Any, mask: Any) -> Any:
            """Pool ``(B, L, D)`` embeddings with boolean ``(B, L)`` mask into ``(B, D)``."""
            bool_mask = mask.to(dtype=torch.bool)
            mask_f = bool_mask.to(dtype=emb.dtype).unsqueeze(-1)
            sum_tokens = (emb * mask_f).sum(dim=1)
            denom = bool_mask.sum(dim=1).clamp(min=1).unsqueeze(-1).to(dtype=emb.dtype)
            return sum_tokens / denom

    class _MLPNet(nn.Module):
        """Multilayer perceptron over mean-pooled covariate token embeddings."""

        def __init__(
            self,
            *,
            n_features: int,
            layers: int,
            hidden_size: int,
            embedding_size: int,
            dropout: float,
            initial_bias: float,
        ) -> None:
            super().__init__()
            self.embedding = _TokenEmbedding(n_features, embedding_size)
            self.pool = _MaskedMeanPool()
            blocks: list[Any] = []
            for idx in range(layers):
                in_dim = embedding_size if idx == 0 else hidden_size
                blocks.append(
                    nn.Sequential(
                        nn.Linear(in_dim, hidden_size),
                        nn.LayerNorm(hidden_size),
                        nn.ReLU(),
                        nn.Dropout(dropout),
                    )
                )
            self.blocks = nn.ModuleList(blocks)
            self.head = nn.Linear(hidden_size, 1)
            with torch.no_grad():
                self.head.bias.fill_(float(initial_bias))

        def forward(self, batch: TokenBatch) -> Any:
            """Compute logits of shape ``(B, 1)`` from a `TokenBatch`."""
            x = self.embedding(batch.feature_ids, batch.feature_values)
            x = self.pool(x, batch.mask)
            for block in self.blocks:
                x = block(x)
            return self.head(x)

    class _ResNetBlock(nn.Module):
        """Pre-LN residual block with expansion factor and dual dropout."""

        def __init__(
            self,
            *,
            hidden_size: int,
            hidden_factor: int,
            hidden_dropout: float,
            residual_dropout: float,
        ) -> None:
            super().__init__()
            inner_size = hidden_size * hidden_factor
            self.norm = nn.LayerNorm(hidden_size)
            self.linear_in = nn.Linear(hidden_size, inner_size)
            self.activation = nn.ReLU()
            self.hidden_dropout = nn.Dropout(hidden_dropout)
            self.linear_out = nn.Linear(inner_size, hidden_size)
            self.residual_dropout = nn.Dropout(residual_dropout)

        def forward(self, x: Any) -> Any:
            """Apply Pre-LN residual transformation preserving shape ``(B, hidden_size)``."""
            h = self.norm(x)
            h = self.linear_in(h)
            h = self.activation(h)
            h = self.hidden_dropout(h)
            h = self.linear_out(h)
            h = self.residual_dropout(h)
            return x + h

    class _ResNetNet(nn.Module):
        """Residual network over mean-pooled covariate token embeddings."""

        def __init__(
            self,
            *,
            n_features: int,
            blocks: int,
            hidden_size: int,
            hidden_factor: int,
            embedding_size: int,
            residual_dropout: float,
            hidden_dropout: float,
            initial_bias: float,
        ) -> None:
            super().__init__()
            self.embedding = _TokenEmbedding(n_features, embedding_size)
            self.pool = _MaskedMeanPool()
            self.stem = nn.Linear(embedding_size, hidden_size)
            self.blocks = nn.ModuleList(
                [
                    _ResNetBlock(
                        hidden_size=hidden_size,
                        hidden_factor=hidden_factor,
                        hidden_dropout=hidden_dropout,
                        residual_dropout=residual_dropout,
                    )
                    for _ in range(blocks)
                ]
            )
            self.final_norm = nn.LayerNorm(hidden_size)
            self.final_activation = nn.ReLU()
            self.head = nn.Linear(hidden_size, 1)
            with torch.no_grad():
                self.head.bias.fill_(float(initial_bias))

        def forward(self, batch: TokenBatch) -> Any:
            """Compute logits of shape ``(B, 1)`` from a `TokenBatch`."""
            x = self.embedding(batch.feature_ids, batch.feature_values)
            x = self.pool(x, batch.mask)
            x = self.stem(x)
            for block in self.blocks:
                x = block(x)
            x = self.final_activation(self.final_norm(x))
            return self.head(x)

    class _TransformerBlock(nn.Module):
        """Pre-LN Transformer encoder block with MultiheadAttention and ReGLU FFN."""

        def __init__(
            self,
            *,
            token_size: int,
            heads: int,
            attention_dropout: float,
            feedforward_dropout: float,
        ) -> None:
            super().__init__()
            ffn_dim = max(token_size, round(token_size * 4 / 3))
            self.norm1 = nn.LayerNorm(token_size)
            self.attn = nn.MultiheadAttention(
                embed_dim=token_size,
                num_heads=heads,
                dropout=attention_dropout,
                batch_first=True,
            )
            self.norm2 = nn.LayerNorm(token_size)
            self.ffn_in = nn.Linear(token_size, 2 * ffn_dim)
            self.ffn_dropout = nn.Dropout(feedforward_dropout)
            self.ffn_out = nn.Linear(ffn_dim, token_size)

        def forward(self, x: Any, *, key_padding_mask: Any) -> Any:
            """Apply self-attention and ReGLU feed-forward updates with residual links."""
            h = self.norm1(x)
            attn_out, _ = self.attn(
                h,
                h,
                h,
                key_padding_mask=key_padding_mask,
                need_weights=False,
            )
            x = x + attn_out
            h2 = self.norm2(x)
            gate, value = self.ffn_in(h2).chunk(2, dim=-1)
            ffn_out = self.ffn_out(self.ffn_dropout(functional.relu(gate) * value))
            return x + ffn_out

    class _TransformerNet(nn.Module):
        """Transformer over covariate tokens with optional sinusoidal time encoding."""

        def __init__(
            self,
            *,
            n_features: int,
            blocks: int,
            token_size: int,
            heads: int,
            attention_dropout: float,
            feedforward_dropout: float,
            initial_bias: float,
        ) -> None:
            super().__init__()
            self.embedding = _TokenEmbedding(n_features, token_size)
            self.time_encoding = _SinusoidalTimeEncoding(token_size)
            self.input_dropout = nn.Dropout(feedforward_dropout)
            self.cls_token = nn.Parameter(torch.empty(1, 1, token_size))
            nn.init.normal_(self.cls_token, mean=0.0, std=0.02)
            self.blocks = nn.ModuleList(
                [
                    _TransformerBlock(
                        token_size=token_size,
                        heads=heads,
                        attention_dropout=attention_dropout,
                        feedforward_dropout=feedforward_dropout,
                    )
                    for _ in range(blocks)
                ]
            )
            self.final_norm = nn.LayerNorm(token_size)
            self.head = nn.Linear(token_size, 1)
            with torch.no_grad():
                self.head.bias.fill_(float(initial_bias))

        def forward(self, batch: TokenBatch) -> Any:
            """Compute logits of shape ``(B, 1)`` from a `TokenBatch`."""
            x = self.embedding(batch.feature_ids, batch.feature_values)
            token_mask = batch.mask.to(dtype=torch.bool)
            if batch.day_offsets is not None and batch.has_time is not None:
                effective_has_time = batch.has_time.to(dtype=torch.bool) & token_mask
                time_enc = self.time_encoding(batch.day_offsets, effective_has_time, dtype=x.dtype)
                x = self.input_dropout(x + time_enc)
            batch_size = x.shape[0]
            cls_tokens = self.cls_token.expand(batch_size, -1, -1)
            x = torch.cat([cls_tokens, x], dim=1)
            cls_mask = torch.ones((batch_size, 1), dtype=torch.bool, device=token_mask.device)
            full_mask = torch.cat([cls_mask, token_mask], dim=1)
            key_padding_mask = ~full_mask
            for block in self.blocks:
                x = block(x, key_padding_mask=key_padding_mask)
            cls_repr = self.final_norm(x)[:, 0, :]
            return self.head(cls_repr)

    return _TorchModuleClasses(
        token_embedding=_TokenEmbedding,
        sinusoidal_time_encoding=_SinusoidalTimeEncoding,
        masked_mean_pool=_MaskedMeanPool,
        mlp_net=_MLPNet,
        resnet_net=_ResNetNet,
        transformer_net=_TransformerNet,
    )


def _clone_state_dict_cpu(model: Any) -> dict[str, Any]:
    """Return an independent CPU deep copy of ``model.state_dict()``."""
    return {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}


def _oom_error_types(torch: Any) -> tuple[type[BaseException], ...]:
    """Return the tuple of PyTorch CUDA out-of-memory exception types."""
    types: list[type[BaseException]] = []
    cuda_oom = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
    if isinstance(cuda_oom, type) and issubclass(cuda_oom, BaseException):
        types.append(cuda_oom)
    generic_oom = getattr(torch, "OutOfMemoryError", None)
    if (
        isinstance(generic_oom, type)
        and issubclass(generic_oom, BaseException)
        and generic_oom not in types
    ):
        types.append(generic_oom)
    return tuple(types)


def _raise_oom_error(torch: Any, model: Any, device: Any, phase: str, error: BaseException) -> None:
    """Release CUDA cache after OOM and raise a four-part `DataError`."""
    model.zero_grad(set_to_none=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    raise DataError(
        message(
            f"PyTorch ran out of GPU memory during {phase}.",
            f"Device {device} could not allocate tensors for this batch and architecture: {error}",
            "Reduce batch_size, hidden_size/token_size, or max_events, or run with device='cpu'.",
            str(device),
        )
    ) from error


def _extract_batch(item: Any) -> TokenBatch:
    """Extract a `TokenBatch` from either a batch or a ``(batch, target)`` pair."""
    if isinstance(item, TokenBatch):
        return item
    if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], TokenBatch):
        return item[0]
    raise DataError(
        message(
            "predict_batches received an unexpected batch object.",
            "Each item must be a TokenBatch or a (TokenBatch, targets) pair.",
            "Pass batches yielded by iter_batches or collate_token_batch.",
            type(item).__name__,
        )
    )


def build_network(config: TorchModelConfig, *, initial_bias: float = 0.0) -> Any:
    """Instantiate a configured PyTorch network module from ``config``.

    Args:
        config: Validated architecture and runtime configuration.
        initial_bias: Initial scalar bias for the output linear layer.

    Returns:
        A configured `torch.nn.Module` accepting a `TokenBatch`.

    Raises:
        DataError: If ``config.n_features <= 0``, ``initial_bias`` is non-finite, or
            the architecture configuration is invalid.
    """
    if not is_int(config.n_features) or int(config.n_features) <= 0:
        raise DataError(
            message(
                "Cannot build a neural network with zero covariates.",
                "Token embeddings require at least one covariate column.",
                "Use the constant-risk fallback for zero-covariate datasets or add covariates.",
                config.n_features,
            )
        )
    if not is_number(initial_bias):
        raise DataError(
            message(
                "Initial output layer bias must be a finite number.",
                "A non-finite bias produces non-finite logits from the first step.",
                "Compute initial_bias from a finite outcome prevalence.",
                initial_bias,
            )
        )
    classes = _torch_classes()
    n_features = int(config.n_features)
    bias = float(initial_bias)
    params = config.params

    if config.arch == "mlp":
        return classes.mlp_net(
            n_features=n_features,
            layers=int(params["layers"]),
            hidden_size=int(params["hidden_size"]),
            embedding_size=int(params["embedding_size"]),
            dropout=float(params["dropout"]),
            initial_bias=bias,
        )
    if config.arch == "resnet":
        return classes.resnet_net(
            n_features=n_features,
            blocks=int(params["blocks"]),
            hidden_size=int(params["hidden_size"]),
            hidden_factor=int(params["hidden_factor"]),
            embedding_size=int(params["embedding_size"]),
            residual_dropout=float(params["residual_dropout"]),
            hidden_dropout=float(params["hidden_dropout"]),
            initial_bias=bias,
        )
    if config.arch == "transformer":
        token_size = int(params["token_size"])
        heads = int(params["heads"])
        if token_size % heads != 0:
            raise DataError(
                message(
                    f"Transformer token_size {token_size} is not divisible by heads {heads}.",
                    "Multi-head attention splits token_size evenly across heads.",
                    "Choose a token_size that is a multiple of heads.",
                    {"token_size": token_size, "heads": heads},
                )
            )
        return classes.transformer_net(
            n_features=n_features,
            blocks=int(params["blocks"]),
            token_size=token_size,
            heads=heads,
            attention_dropout=float(params["attention_dropout"]),
            feedforward_dropout=float(params["feedforward_dropout"]),
            initial_bias=bias,
        )
    raise DataError(
        message(
            f"Unknown PyTorch model architecture {config.arch!r}.",
            "Supported architectures are 'mlp', 'resnet', and 'transformer'.",
            "Pass a TorchModelConfig for one of the supported architectures.",
            config.arch,
        )
    )


def lr_range_test(
    model: Any,
    *,
    batch_iter_factory: Callable[[], Iterable[tuple[TokenBatch, Any]]],
    loss_fn: LossFunction,
    weight_decay: float,
    device: Any,
    min_lr: float = 1e-6,
    max_lr: float = 1.0,
    num_steps: int = 40,
    beta: float = 0.05,
    divergence_factor: float = 4.0,
) -> float:
    """Run an exponential learning-rate range test on training batches only.

    Saves a CPU copy of ``model.state_dict()`` before sweeping and restores the exact
    initial weights and cleared gradient state before returning (including on errors).

    Args:
        model: Neural network module to probe.
        batch_iter_factory: Zero-argument callable yielding ``(TokenBatch, targets)``
            training batches only.
        loss_fn: Mean-reduced loss function implementing `LossFunction`.
        weight_decay: AdamW weight decay coefficient.
        device: Target PyTorch device.
        min_lr: Starting learning rate of the exponential sweep.
        max_lr: Final learning rate of the exponential sweep.
        num_steps: Maximum number of optimizer steps to run.
        beta: Exponential smoothing weight applied to each step's raw loss.
        divergence_factor: Early stop multiplier over the best smoothed loss seen.

    Returns:
        Suggested learning rate in ``[1e-5, 1e-1]``, falling back to ``1e-3`` if no
        downward slope is observed.
    """
    torch = import_torch()
    if not is_int(num_steps) or int(num_steps) < 1:
        raise SpecError(
            message(
                "lr_range_test requires num_steps >= 1.",
                "At least one step is needed to evaluate a learning rate.",
                "Pass a positive integer for num_steps.",
                num_steps,
            )
        )
    if not is_number(min_lr) or not is_number(max_lr) or float(min_lr) <= 0.0:
        raise SpecError(
            message(
                "lr_range_test requires positive finite min_lr and max_lr.",
                "Exponential learning-rate sweeps require positive bounds.",
                "Pass positive floats with min_lr <= max_lr.",
                (min_lr, max_lr),
            )
        )
    if float(max_lr) < float(min_lr):
        raise SpecError(
            message(
                "lr_range_test requires max_lr >= min_lr.",
                "The sweep increases learning rate from min_lr to max_lr.",
                "Pass max_lr >= min_lr.",
                (min_lr, max_lr),
            )
        )

    was_training = bool(model.training)
    initial_state = _clone_state_dict_cpu(model)
    oom_types = _oom_error_types(torch)
    steps_limit = int(num_steps)
    lo_lr = float(min_lr)
    hi_lr = float(max_lr)
    smooth_beta = float(beta)
    div_factor = float(divergence_factor)

    lrs: list[float] = []
    smoothed_losses: list[float] = []
    smoothed: float | None = None
    best_loss = math.inf

    try:
        model.to(device)
        model.train()
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lo_lr,
            weight_decay=float(weight_decay),
        )
        step = 0
        stop_early = False
        while step < steps_limit and not stop_early:
            saw_batch = False
            for batch, targets in batch_iter_factory():
                if targets is None:
                    raise DataError(
                        message(
                            "lr_range_test received a batch without targets.",
                            "Computing training loss requires binary outcome targets.",
                            "Pass a training batch iterator that yields (TokenBatch, targets).",
                            None,
                        )
                    )
                saw_batch = True
                lr = (
                    lo_lr
                    if steps_limit == 1
                    else lo_lr * ((hi_lr / lo_lr) ** (step / float(steps_limit - 1)))
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                batch_dev = batch.to(device)
                targets_dev = targets.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(batch_dev)
                loss = loss_fn.compute(logits, targets_dev)
                raw_loss = float(loss.detach().item())
                if not math.isfinite(raw_loss):
                    stop_early = True
                    break

                if smoothed is None:
                    smoothed = raw_loss
                else:
                    smoothed = smooth_beta * raw_loss + (1.0 - smooth_beta) * smoothed

                if not math.isfinite(smoothed):
                    stop_early = True
                    break

                if step > 0 and smoothed > div_factor * max(best_loss, 1e-8):
                    stop_early = True
                    break

                if smoothed < best_loss:
                    best_loss = smoothed

                lrs.append(lr)
                smoothed_losses.append(smoothed)

                loss.backward()
                optimizer.step()
                step += 1
                if step >= steps_limit:
                    break
            if not saw_batch:
                break
    except oom_types as error:
        _raise_oom_error(torch, model, device, "learning-rate range test", error)
    finally:
        model.zero_grad(set_to_none=True)
        model.load_state_dict(initial_state, strict=True)
        model.train(was_training)

    if len(smoothed_losses) < 2:
        return _DEFAULT_LR_FALLBACK

    deltas = [smoothed_losses[i] - smoothed_losses[i - 1] for i in range(1, len(smoothed_losses))]
    min_delta_idx = min(range(len(deltas)), key=lambda idx: deltas[idx])
    if deltas[min_delta_idx] >= 0.0:
        return _DEFAULT_LR_FALLBACK

    best_lr = lrs[min_delta_idx]
    suggested = best_lr / 10.0
    return float(min(max(suggested, _LR_MIN_CLAMP), _LR_MAX_CLAMP))


def _evaluate_val_loss(
    model: Any,
    val_batches_fn: Callable[[], Iterable[tuple[TokenBatch, Any]]],
    loss_fn: LossFunction,
    device: Any,
    torch: Any,
) -> float:
    """Compute sample-weighted mean validation loss under ``eval()`` and ``no_grad()``."""
    model.eval()
    total_loss = 0.0
    total_count = 0
    with torch.no_grad():
        for batch, targets in val_batches_fn():
            if targets is None:
                raise DataError(
                    message(
                        "Validation batch iterator yielded a batch without targets.",
                        "Early stopping requires targets to compute validation loss.",
                        "Pass a validation batch iterator yielding (TokenBatch, targets).",
                        None,
                    )
                )
            batch_n = int(targets.reshape(-1).numel())
            if batch_n == 0:
                continue
            logits = model(batch.to(device))
            loss = loss_fn.compute(logits, targets.to(device))
            loss_val = float(loss.detach().item())
            if not math.isfinite(loss_val):
                raise DataError(
                    message(
                        "Validation loss became non-finite during neural network training.",
                        "NaN or Inf validation loss indicates numerical instability.",
                        "Lower learning_rate, inspect covariate scaling, or increase weight_decay.",
                        loss_val,
                    )
                )
            total_loss += loss_val * batch_n
            total_count += batch_n
    if total_count == 0:
        raise DataError(
            message(
                "Validation batch iterator yielded no rows.",
                "Early stopping requires at least one validation row.",
                "Ensure the validation split is non-empty or pass val_batches_fn=None.",
                0,
            )
        )
    return total_loss / float(total_count)


def train_network(
    model: Any,
    *,
    train_batches_fn: Callable[[], Iterable[tuple[TokenBatch, Any]]],
    val_batches_fn: Callable[[], Iterable[tuple[TokenBatch, Any]]] | None,
    loss_fn: LossFunction,
    epochs: int,
    learning_rate: float | Literal["auto"],
    weight_decay: float,
    patience: int,
    device: Any,
    seed: int,
) -> TrainResult:
    """Train a PyTorch network with AdamW, optional LR range test, and early stopping.

    Args:
        model: Network module built by `build_network`.
        train_batches_fn: Zero-argument callable producing an iterable of
            ``(TokenBatch, targets)`` training batches for one epoch.
        val_batches_fn: Optional zero-argument callable producing validation batches.
            When provided, enables ``ReduceLROnPlateau`` and early stopping returning
            the best CPU checkpoint. When ``None``, trains for exactly ``epochs`` epochs.
        loss_fn: Mean-reduced loss implementing `LossFunction`.
        epochs: Maximum number of training epochs (must be ``>= 1``).
        learning_rate: Positive float learning rate, or ``"auto"`` to run
            `lr_range_test` on ``train_batches_fn``.
        weight_decay: Non-negative AdamW weight decay.
        patience: Epochs without validation improvement before early stopping.
        device: Target PyTorch device.
        seed: Random seed for PyTorch CPU and CUDA RNGs.

    Returns:
        `TrainResult` containing a CPU copy of the selected ``state_dict``,
        1-indexed ``best_epoch``, resolved ``learning_rate``, and loss histories.
    """
    torch = import_torch()
    if not is_int(epochs) or int(epochs) < 1:
        raise SpecError(
            message(
                "epochs must be a whole number >= 1.",
                "Training needs at least one pass over the data.",
                "Pass epochs >= 1.",
                epochs,
            )
        )
    if not is_int(patience) or int(patience) < 1:
        raise SpecError(
            message(
                "patience must be a whole number >= 1.",
                "Early stopping needs at least one epoch of patience.",
                "Pass patience >= 1.",
                patience,
            )
        )
    if not is_number(weight_decay) or float(weight_decay) < 0.0:
        raise SpecError(
            message(
                "weight_decay must be a finite number >= 0.",
                "AdamW requires a non-negative weight decay coefficient.",
                "Pass weight_decay >= 0.0.",
                weight_decay,
            )
        )
    if learning_rate != "auto" and (not is_number(learning_rate) or float(learning_rate) <= 0.0):
        raise SpecError(
            message(
                "learning_rate must be a positive finite number or 'auto'.",
                "AdamW requires a positive step size.",
                "Pass a positive float or 'auto'.",
                learning_rate,
            )
        )

    torch.manual_seed(int(seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))

    oom_types = _oom_error_types(torch)
    try:
        model.to(device)
    except oom_types as error:
        _raise_oom_error(torch, model, device, "training", error)

    if learning_rate == "auto":
        resolved_lr = lr_range_test(
            model,
            batch_iter_factory=train_batches_fn,
            loss_fn=loss_fn,
            weight_decay=float(weight_decay),
            device=device,
        )
    else:
        resolved_lr = float(learning_rate)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=resolved_lr,
        weight_decay=float(weight_decay),
    )
    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=max(1, int(patience) // 2),
        )
        if val_batches_fn is not None
        else None
    )

    train_losses: list[float] = []
    val_losses: list[float] = []
    best_val_loss = math.inf
    best_epoch = 1
    best_state: dict[str, Any] | None = None
    epochs_without_improvement = 0
    total_epochs = int(epochs)
    patience_limit = int(patience)

    try:
        with progress_scope(f"Training {type(model).__name__}: epoch 0/{total_epochs}") as prog:
            for epoch in range(1, total_epochs + 1):
                prog.update(f"Training {type(model).__name__}: epoch {epoch}/{total_epochs}")
                model.train()
                epoch_loss_sum = 0.0
                epoch_count = 0

                for batch, targets in train_batches_fn():
                    if targets is None:
                        raise DataError(
                            message(
                                "Training batch iterator yielded a batch without targets.",
                                "Computing training loss requires binary outcome targets.",
                                "Pass a training batch iterator yielding (TokenBatch, targets).",
                                None,
                            )
                        )
                    batch_n = int(targets.reshape(-1).numel())
                    if batch_n == 0:
                        continue
                    batch_dev = batch.to(device)
                    targets_dev = targets.to(device)
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(batch_dev)
                    loss = loss_fn.compute(logits, targets_dev)
                    loss_val = float(loss.detach().item())
                    if not math.isfinite(loss_val):
                        raise DataError(
                            message(
                                "Training loss became non-finite during neural network training.",
                                "NaN or Inf loss prevents further gradient updates.",
                                "Lower learning_rate, check covariate scaling, or raise "
                                "weight_decay.",
                                loss_val,
                            )
                        )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), _GRAD_CLIP_NORM)
                    optimizer.step()
                    epoch_loss_sum += loss_val * batch_n
                    epoch_count += batch_n

                if epoch_count == 0:
                    raise DataError(
                        message(
                            "Training batch iterator yielded no rows.",
                            "Neural network training requires at least one training row.",
                            "Provide a non-empty training dataset.",
                            0,
                        )
                    )

                train_losses.append(epoch_loss_sum / float(epoch_count))

                if val_batches_fn is not None:
                    val_loss = _evaluate_val_loss(model, val_batches_fn, loss_fn, device, torch)
                    val_losses.append(val_loss)
                    assert scheduler is not None
                    scheduler.step(val_loss)

                    if val_loss < best_val_loss - _EARLY_STOP_TOLERANCE:
                        best_val_loss = val_loss
                        best_epoch = epoch
                        best_state = _clone_state_dict_cpu(model)
                        epochs_without_improvement = 0
                    else:
                        epochs_without_improvement += 1
                        if epochs_without_improvement >= patience_limit:
                            break
    except oom_types as error:
        _raise_oom_error(torch, model, device, "training", error)

    model.zero_grad(set_to_none=True)

    if val_batches_fn is not None:
        assert best_state is not None
        model.load_state_dict(best_state, strict=True)
        return TrainResult(
            state_dict=best_state,
            best_epoch=best_epoch,
            learning_rate=resolved_lr,
            train_losses=tuple(train_losses),
            val_losses=tuple(val_losses),
        )

    final_state = _clone_state_dict_cpu(model)
    return TrainResult(
        state_dict=final_state,
        best_epoch=total_epochs,
        learning_rate=resolved_lr,
        train_losses=tuple(train_losses),
        val_losses=(),
    )


def predict_batches(
    model: Any,
    batches: Iterable[TokenBatch] | Iterable[tuple[TokenBatch, Any]],
    loss_fn: LossFunction,
    *,
    device: Any,
) -> NDArray[np.float64]:
    """Run inference over token batches and return validated risk probabilities.

    Args:
        model: Trained PyTorch network module.
        batches: Iterable of `TokenBatch` or ``(TokenBatch, targets)`` pairs.
        loss_fn: Loss object providing ``predict_risk(logits)``.
        device: Target PyTorch device.

    Returns:
        Contiguous 1D ``float64`` NumPy array of finite probabilities in ``[0, 1]``.

    Raises:
        DataError: On CUDA OOM, non-finite predictions, or probabilities outside ``[0, 1]``.
    """
    torch = import_torch()
    oom_types = _oom_error_types(torch)
    chunks: list[NDArray[np.float64]] = []

    try:
        model.to(device)
        model.eval()
        with torch.no_grad():
            for item in batches:
                batch = _extract_batch(item)
                logits = model(batch.to(device))
                probs_t = (
                    loss_fn.predict_risk(logits)
                    .detach()
                    .to(device="cpu", dtype=torch.float64)
                    .reshape(-1)
                )
                probs = np.asarray(probs_t.numpy(), dtype=np.float64)
                if probs.size and not np.all(np.isfinite(probs)):
                    raise DataError(
                        message(
                            "PyTorch model produced non-finite risk predictions.",
                            "Predicted risks must be finite probabilities in [0, 1].",
                            "Inspect model weights and input covariate values for overflow or NaN.",
                            "non-finite",
                        )
                    )
                if probs.size and (bool(np.any(probs < 0.0)) or bool(np.any(probs > 1.0))):
                    bad_min = float(np.min(probs))
                    bad_max = float(np.max(probs))
                    raise DataError(
                        message(
                            "PyTorch model produced risk predictions outside [0, 1].",
                            "Predicted probabilities must lie within the unit interval.",
                            "Ensure loss_fn.predict_risk maps logits onto [0, 1].",
                            (bad_min, bad_max),
                        )
                    )
                chunks.append(probs)
    except oom_types as error:
        _raise_oom_error(torch, model, device, "prediction", error)

    if not chunks:
        return np.ascontiguousarray(np.empty(0, dtype=np.float64), dtype=np.float64)
    return np.ascontiguousarray(np.concatenate(chunks), dtype=np.float64)
