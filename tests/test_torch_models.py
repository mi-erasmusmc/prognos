"""Unit tests for PyTorch architectures, LR range test, training, and inference."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pytest

from prognos._backends._torch_types import (
    ArchName,
    BinaryLogLoss,
    TokenBatch,
    TorchModelConfig,
)
from prognos._backends.torch_models import (
    TrainResult,
    _torch_classes,
    build_network,
    lr_range_test,
    predict_batches,
    train_network,
)
from prognos._errors import DataError, SpecError

if TYPE_CHECKING:
    from numpy.typing import NDArray

pytestmark = pytest.mark.torch

torch = pytest.importorskip("torch")


def _make_config(
    arch: ArchName,
    *,
    n_features: int = 8,
    has_temporal_events: bool = False,
    params: dict[str, int | float] | None = None,
) -> TorchModelConfig:
    defaults: dict[ArchName, dict[str, int | float]] = {
        "mlp": {
            "layers": 2,
            "hidden_size": 16,
            "embedding_size": 8,
            "dropout": 0.1,
        },
        "resnet": {
            "blocks": 2,
            "hidden_size": 16,
            "hidden_factor": 2,
            "embedding_size": 8,
            "residual_dropout": 0.1,
            "hidden_dropout": 0.2,
        },
        "transformer": {
            "blocks": 2,
            "token_size": 16,
            "heads": 4,
            "attention_dropout": 0.1,
            "feedforward_dropout": 0.1,
            "max_events": 32,
        },
    }
    return TorchModelConfig(
        arch=arch,
        n_features=n_features,
        params=params if params is not None else defaults[arch],
        batch_size=8,
        device="cpu",
        has_temporal_events=has_temporal_events,
    )


def _make_batch(
    feature_ids: list[list[int]],
    feature_values: list[list[float]],
    mask: list[list[bool]],
    *,
    day_offsets: list[list[float]] | None = None,
    has_time: list[list[bool]] | None = None,
) -> TokenBatch:
    mask_t = torch.tensor(mask, dtype=torch.bool)
    return TokenBatch(
        feature_ids=torch.tensor(feature_ids, dtype=torch.long),
        feature_values=torch.tensor(feature_values, dtype=torch.float32),
        mask=mask_t,
        day_offsets=(
            None if day_offsets is None else torch.tensor(day_offsets, dtype=torch.float32)
        ),
        has_time=None if has_time is None else torch.tensor(has_time, dtype=torch.bool),
        lengths=mask_t.sum(dim=1, dtype=torch.long),
    )


def _synthetic_batches(
    *,
    n_rows: int = 32,
    n_features: int = 6,
    batch_size: int = 8,
    temporal: bool = False,
    seed: int = 42,
) -> list[tuple[TokenBatch, torch.Tensor]]:
    """Build deterministic linearly separable synthetic token batches."""
    rng = np.random.default_rng(seed)
    batches: list[tuple[TokenBatch, torch.Tensor]] = []
    for start in range(0, n_rows, batch_size):
        bsz = min(batch_size, n_rows - start)
        y = np.array([(start + i) % 2 for i in range(bsz)], dtype=np.float32)
        ids: list[list[int]] = []
        vals: list[list[float]] = []
        masks: list[list[bool]] = []
        offsets: list[list[float]] = []
        has_times: list[list[bool]] = []
        for i in range(bsz):
            if y[i] > 0.5:
                row_ids = [1, 2, int(rng.integers(3, n_features + 1))]
                row_vals = [1.0, 2.0, float(rng.uniform(0.5, 1.5))]
                row_offsets = [0.0, -7.0, -30.0]
            else:
                row_ids = [3, 4, 0]
                row_vals = [1.0, 1.5, 0.0]
                row_offsets = [0.0, -180.0, 0.0]
            row_mask = [fid != 0 for fid in row_ids]
            row_has_time = [False, True, row_ids[2] != 0]
            ids.append(row_ids)
            vals.append(row_vals)
            masks.append(row_mask)
            offsets.append(row_offsets)
            has_times.append(row_has_time)
        batch = _make_batch(
            ids,
            vals,
            masks,
            day_offsets=offsets if temporal else None,
            has_time=has_times if temporal else None,
        )
        batches.append((batch, torch.tensor(y, dtype=torch.float32)))
    return batches


def test_token_embedding_scales_values_and_zeros_padding() -> None:
    classes = _torch_classes()
    emb = classes.token_embedding(n_features=4, embedding_size=6)
    assert torch.all(emb.embedding.weight[0] == 0.0)

    ids = torch.tensor([[0, 1, 2]], dtype=torch.long)
    vals = torch.tensor([[0.0, 1.0, 2.5]], dtype=torch.float32)
    out = emb(ids, vals)
    assert out.shape == (1, 3, 6)
    assert torch.all(out[0, 0] == 0.0)
    assert torch.allclose(out[0, 1], emb.embedding.weight[1])
    assert torch.allclose(out[0, 2], emb.embedding.weight[2] * 2.5)

    out.sum().backward()
    assert emb.embedding.weight.grad is not None
    assert torch.all(emb.embedding.weight.grad[0] == 0.0)


@pytest.mark.parametrize("token_size", [1, 7, 8, 15])
def test_sinusoidal_time_encoding_even_odd_and_large_offsets(token_size: int) -> None:
    classes = _torch_classes()
    enc = classes.sinusoidal_time_encoding(token_size)
    day_offsets = torch.tensor([[0.0, -1.0, -50000.0, -10.0]], dtype=torch.float32)
    has_time = torch.tensor([[False, True, True, False]], dtype=torch.bool)

    pe = enc(day_offsets, has_time, dtype=torch.float32)
    assert pe.shape == (1, 4, token_size)
    assert torch.all(torch.isfinite(pe))
    # Static and PAD positions receive exact zero contribution.
    assert torch.all(pe[0, 0] == 0.0)
    assert torch.all(pe[0, 3] == 0.0)
    # Different dated offsets yield distinct encodings.
    assert not torch.allclose(pe[0, 1], pe[0, 2])
    # Non-persistent buffer keeps state_dict clean for safetensors persistence.
    assert enc.state_dict() == {}


def test_masked_mean_pool_empty_and_non_empty_rows() -> None:
    classes = _torch_classes()
    pool = classes.masked_mean_pool()
    emb = torch.tensor(
        [
            [[2.0, 4.0], [6.0, 8.0], [100.0, 200.0]],
            [[9.0, 9.0], [9.0, 9.0], [9.0, 9.0]],
        ],
        dtype=torch.float32,
    )
    mask = torch.tensor([[True, True, False], [False, False, False]], dtype=torch.bool)
    pooled = pool(emb, mask)
    assert pooled.shape == (2, 2)
    assert torch.allclose(pooled[0], torch.tensor([4.0, 6.0]))
    assert torch.allclose(pooled[1], torch.tensor([0.0, 0.0]))


def test_build_network_validation_errors() -> None:
    with pytest.raises(DataError, match="zero covariates"):
        build_network(_make_config("mlp", n_features=0))

    with pytest.raises(DataError, match="Initial output layer bias"):
        build_network(_make_config("mlp"), initial_bias=float("nan"))

    bad_transformer = _make_config(
        "transformer",
        params={
            "blocks": 1,
            "token_size": 10,
            "heads": 3,
            "attention_dropout": 0.0,
            "feedforward_dropout": 0.0,
            "max_events": 16,
        },
    )
    with pytest.raises(DataError, match="divisible by heads"):
        build_network(bad_transformer)


@pytest.mark.parametrize("arch", ["mlp", "resnet", "transformer"])
def test_forward_shapes_initial_bias_and_batch_size_one(arch: ArchName) -> None:
    torch.manual_seed(7)
    init_bias = -1.35
    model = build_network(_make_config(arch), initial_bias=init_bias)
    assert math.isclose(float(model.head.bias.item()), init_bias, rel_tol=1e-6)

    batch_multi = _make_batch(
        [[1, 2, 0], [3, 4, 5], [6, 0, 0]],
        [[1.0, 0.5, 0.0], [1.0, 2.0, -0.5], [1.0, 0.0, 0.0]],
        [[True, True, False], [True, True, True], [True, False, False]],
    )
    batch_single = _make_batch([[2, 5]], [[1.0, 1.5]], [[True, True]])

    for mode_train in (True, False):
        model.train(mode_train)
        out_multi = model(batch_multi)
        assert out_multi.shape == (3, 1)
        assert torch.all(torch.isfinite(out_multi))

        out_single = model(batch_single)
        assert out_single.shape == (1, 1)
        assert torch.all(torch.isfinite(out_single))


@pytest.mark.parametrize("arch", ["mlp", "resnet", "transformer"])
def test_empty_rows_produce_finite_outputs_and_gradients(arch: ArchName) -> None:
    torch.manual_seed(11)
    model = build_network(_make_config(arch))
    model.train()

    empty_single = _make_batch([[0]], [[0.0]], [[False]])
    out_single = model(empty_single)
    assert out_single.shape == (1, 1)
    assert torch.all(torch.isfinite(out_single))
    out_single.sum().backward()
    for param in model.parameters():
        if param.grad is not None:
            assert torch.all(torch.isfinite(param.grad))

    model.zero_grad(set_to_none=True)
    mixed = _make_batch(
        [[0, 0], [1, 4]],
        [[0.0, 0.0], [1.0, 2.0]],
        [[False, False], [True, True]],
        day_offsets=[[0.0, 0.0], [0.0, -50000.0]],
        has_time=[[False, False], [False, True]],
    )
    out_mixed = model(mixed)
    assert out_mixed.shape == (2, 1)
    assert torch.all(torch.isfinite(out_mixed))
    out_mixed.sum().backward()
    for param in model.parameters():
        if param.grad is not None:
            assert torch.all(torch.isfinite(param.grad))


def test_transformer_odd_token_size_large_offset_and_static_time_invariance() -> None:
    torch.manual_seed(19)
    cfg = _make_config(
        "transformer",
        n_features=6,
        has_temporal_events=True,
        params={
            "blocks": 2,
            "token_size": 15,
            "heads": 3,
            "attention_dropout": 0.0,
            "feedforward_dropout": 0.0,
            "max_events": 16,
        },
    )
    model = build_network(cfg)
    model.eval()

    batch_a = _make_batch(
        [[1, 2, 3]],
        [[1.0, 1.0, 1.0]],
        [[True, True, True]],
        day_offsets=[[0.0, -50000.0, -7.0]],
        has_time=[[False, True, True]],
    )
    # Changing day_offset on a static token (has_time=False) must have zero effect.
    batch_b = _make_batch(
        [[1, 2, 3]],
        [[1.0, 1.0, 1.0]],
        [[True, True, True]],
        day_offsets=[[-9999.0, -50000.0, -7.0]],
        has_time=[[False, True, True]],
    )
    # Changing day_offset on a dated token (has_time=True) must change output.
    batch_c = _make_batch(
        [[1, 2, 3]],
        [[1.0, 1.0, 1.0]],
        [[True, True, True]],
        day_offsets=[[0.0, -1.0, -7.0]],
        has_time=[[False, True, True]],
    )

    with torch.no_grad():
        out_a = model(batch_a)
        out_b = model(batch_b)
        out_c = model(batch_c)

    assert out_a.shape == (1, 1)
    assert torch.all(torch.isfinite(out_a))
    assert torch.allclose(out_a, out_b, atol=1e-6)
    assert not torch.allclose(out_a, out_c, atol=1e-6)


def test_lr_range_test_restores_exact_weights_and_clears_grads() -> None:
    torch.manual_seed(3)
    model = build_network(_make_config("mlp", n_features=6))
    model.eval()
    before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    batches = _synthetic_batches(n_rows=24, n_features=6, batch_size=8, seed=1)

    lr = lr_range_test(
        model,
        batch_iter_factory=lambda: iter(batches),
        loss_fn=BinaryLogLoss(),
        weight_decay=1e-5,
        device=torch.device("cpu"),
        num_steps=16,
    )
    assert 1e-5 <= lr <= 1e-1
    assert model.training is False
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor.cpu(), before[name]), f"Weight drifted for {name}"
    for param in model.parameters():
        assert param.grad is None


def test_lr_range_test_restores_weights_when_loss_becomes_nonfinite() -> None:
    torch.manual_seed(5)
    model = build_network(_make_config("resnet", n_features=6))
    before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    batches = _synthetic_batches(n_rows=8, n_features=6, batch_size=8, seed=2)

    class _ExplodingLoss:
        def compute(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            return logits.sum() * float("nan")

        def predict_risk(self, logits: torch.Tensor) -> torch.Tensor:
            return torch.sigmoid(logits.reshape(-1))

        def initial_bias(self, outcome: NDArray[np.bool_]) -> float:
            return 0.0

    lr = lr_range_test(
        model,
        batch_iter_factory=lambda: iter(batches),
        loss_fn=_ExplodingLoss(),
        weight_decay=0.0,
        device=torch.device("cpu"),
        num_steps=10,
    )
    assert lr == pytest.approx(1e-3)
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor.cpu(), before[name])
    for param in model.parameters():
        assert param.grad is None


def test_train_network_deterministic_cpu_and_early_stopping_checkpoint() -> None:
    train_batches = _synthetic_batches(n_rows=24, n_features=6, batch_size=8, seed=10)
    # Inverted labels on validation encourage fast overfitting so early stopping triggers.
    val_batches = [
        (batch, 1.0 - targets)
        for batch, targets in _synthetic_batches(n_rows=16, n_features=6, batch_size=8, seed=20)
    ]

    results: list[TrainResult] = []
    for _ in range(2):
        torch.manual_seed(123)
        model = build_network(_make_config("mlp", n_features=6))
        res = train_network(
            model,
            train_batches_fn=lambda: iter(train_batches),
            val_batches_fn=lambda: iter(val_batches),
            loss_fn=BinaryLogLoss(),
            epochs=15,
            learning_rate=0.05,
            weight_decay=0.0,
            patience=2,
            device=torch.device("cpu"),
            seed=123,
        )
        results.append(res)

    r1, r2 = results
    assert r1.best_epoch == r2.best_epoch
    assert r1.train_losses == r2.train_losses
    assert r1.val_losses == r2.val_losses
    assert len(r1.val_losses) < 15
    assert 1 <= r1.best_epoch <= len(r1.val_losses)
    for key in r1.state_dict:
        assert r1.state_dict[key].device.type == "cpu"
        assert torch.equal(r1.state_dict[key], r2.state_dict[key])

    # Returned checkpoint reproduces the exact best validation loss recorded.
    check_model = build_network(_make_config("mlp", n_features=6))
    check_model.load_state_dict(r1.state_dict, strict=True)
    check_model.eval()
    loss_fn = BinaryLogLoss()
    total_loss = 0.0
    total_n = 0
    with torch.no_grad():
        for batch, targets in val_batches:
            n = int(targets.numel())
            total_loss += float(loss_fn.compute(check_model(batch), targets).item()) * n
            total_n += n
    assert total_loss / total_n == pytest.approx(r1.val_losses[r1.best_epoch - 1], abs=1e-6)


def test_train_network_auto_lr_and_final_refit_without_validation() -> None:
    torch.manual_seed(99)
    model = build_network(_make_config("transformer", n_features=6, has_temporal_events=True))
    train_batches = _synthetic_batches(
        n_rows=16, n_features=6, batch_size=8, temporal=True, seed=30
    )

    result = train_network(
        model,
        train_batches_fn=lambda: iter(train_batches),
        val_batches_fn=None,
        loss_fn=BinaryLogLoss(),
        epochs=3,
        learning_rate="auto",
        weight_decay=1e-5,
        patience=2,
        device=torch.device("cpu"),
        seed=99,
    )
    assert result.best_epoch == 3
    assert result.val_losses == ()
    assert len(result.train_losses) == 3
    assert 1e-5 <= result.learning_rate <= 1e-1
    assert all(t.device.type == "cpu" for t in result.state_dict.values())


def test_mean_loss_batch_size_invariance() -> None:
    """Scaling batch size via replication must keep mean step loss O(1), not O(B)."""
    torch.manual_seed(17)
    model = build_network(_make_config("resnet", n_features=6))
    model.eval()
    loss_fn = BinaryLogLoss()

    base_batch, base_targets = _synthetic_batches(n_rows=4, n_features=6, batch_size=4, seed=7)[0]
    repeat = 16
    big_batch = TokenBatch(
        feature_ids=base_batch.feature_ids.repeat(repeat, 1),
        feature_values=base_batch.feature_values.repeat(repeat, 1),
        mask=base_batch.mask.repeat(repeat, 1),
        day_offsets=None,
        has_time=None,
        lengths=base_batch.lengths.repeat(repeat),
    )
    big_targets = base_targets.repeat(repeat)

    with torch.no_grad():
        loss_small = float(loss_fn.compute(model(base_batch), base_targets).item())
        loss_big = float(loss_fn.compute(model(big_batch), big_targets).item())

    assert loss_big == pytest.approx(loss_small, rel=1e-5, abs=1e-5)


def test_predict_batches_formats_empty_and_validation_guards() -> None:
    torch.manual_seed(21)
    model = build_network(_make_config("mlp", n_features=6))
    batches = _synthetic_batches(n_rows=12, n_features=6, batch_size=5, seed=8)
    loss_fn = BinaryLogLoss()

    probs_pairs = predict_batches(model, batches, loss_fn, device=torch.device("cpu"))
    probs_raw = predict_batches(model, [b for b, _ in batches], loss_fn, device=torch.device("cpu"))
    assert probs_pairs.dtype == np.float64
    assert probs_pairs.shape == (12,)
    assert probs_pairs.flags.c_contiguous
    assert np.all(np.isfinite(probs_pairs))
    assert np.all((probs_pairs >= 0.0) & (probs_pairs <= 1.0))
    assert np.array_equal(probs_pairs, probs_raw)

    empty = predict_batches(model, [], loss_fn, device=torch.device("cpu"))
    assert empty.dtype == np.float64
    assert empty.shape == (0,)
    assert empty.flags.c_contiguous

    class _OutOfBoundsLoss:
        def compute(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            return logits.mean()

        def predict_risk(self, logits: torch.Tensor) -> torch.Tensor:
            return torch.full((logits.shape[0],), 1.5, dtype=logits.dtype)

        def initial_bias(self, outcome: NDArray[np.bool_]) -> float:
            return 0.0

    with pytest.raises(DataError, match="outside"):
        predict_batches(model, batches, _OutOfBoundsLoss(), device=torch.device("cpu"))


def test_train_network_errors_on_nonfinite_loss_empty_batches_and_oom() -> None:
    model = build_network(_make_config("mlp", n_features=6))
    batches = _synthetic_batches(n_rows=8, n_features=6, batch_size=8, seed=9)

    with pytest.raises(SpecError, match="epochs"):
        train_network(
            model,
            train_batches_fn=lambda: iter(batches),
            val_batches_fn=None,
            loss_fn=BinaryLogLoss(),
            epochs=0,
            learning_rate=1e-3,
            weight_decay=0.0,
            patience=2,
            device=torch.device("cpu"),
            seed=0,
        )

    with pytest.raises(DataError, match="no rows"):
        train_network(
            model,
            train_batches_fn=lambda: iter([]),
            val_batches_fn=None,
            loss_fn=BinaryLogLoss(),
            epochs=1,
            learning_rate=1e-3,
            weight_decay=0.0,
            patience=2,
            device=torch.device("cpu"),
            seed=0,
        )

    class _NaNLoss:
        def compute(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            return logits.sum() * float("nan")

        def predict_risk(self, logits: torch.Tensor) -> torch.Tensor:
            return torch.sigmoid(logits.reshape(-1))

        def initial_bias(self, outcome: NDArray[np.bool_]) -> float:
            return 0.0

    with pytest.raises(DataError, match="non-finite"):
        train_network(
            model,
            train_batches_fn=lambda: iter(batches),
            val_batches_fn=None,
            loss_fn=_NaNLoss(),
            epochs=1,
            learning_rate=1e-3,
            weight_decay=0.0,
            patience=2,
            device=torch.device("cpu"),
            seed=0,
        )

    class _OOMLoss:
        def compute(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            raise torch.cuda.OutOfMemoryError("simulated CUDA OOM")

        def predict_risk(self, logits: torch.Tensor) -> torch.Tensor:
            raise torch.cuda.OutOfMemoryError("simulated CUDA OOM")

        def initial_bias(self, outcome: NDArray[np.bool_]) -> float:
            return 0.0

    with pytest.raises(DataError, match="GPU memory"):
        train_network(
            model,
            train_batches_fn=lambda: iter(batches),
            val_batches_fn=None,
            loss_fn=_OOMLoss(),
            epochs=1,
            learning_rate=1e-3,
            weight_decay=0.0,
            patience=2,
            device=torch.device("cpu"),
            seed=0,
        )

    with pytest.raises(DataError, match="GPU memory"):
        predict_batches(model, batches, _OOMLoss(), device=torch.device("cpu"))


@pytest.mark.gpu
@pytest.mark.parametrize("arch", ["mlp", "resnet", "transformer"])
def test_cuda_training_and_prediction(arch: ArchName) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available in this environment")

    cuda_device = torch.device("cuda")
    temporal = arch == "transformer"
    train_batches = _synthetic_batches(
        n_rows=24, n_features=6, batch_size=8, temporal=temporal, seed=101
    )
    val_batches = _synthetic_batches(
        n_rows=8, n_features=6, batch_size=8, temporal=temporal, seed=202
    )

    torch.manual_seed(77)
    model = build_network(_make_config(arch, n_features=6, has_temporal_events=temporal))
    result = train_network(
        model,
        train_batches_fn=lambda: iter(train_batches),
        val_batches_fn=lambda: iter(val_batches),
        loss_fn=BinaryLogLoss(),
        epochs=4,
        learning_rate="auto",
        weight_decay=1e-5,
        patience=2,
        device=cuda_device,
        seed=77,
    )
    assert 1 <= result.best_epoch <= 4
    assert all(tensor.device.type == "cpu" for tensor in result.state_dict.values())

    probs = predict_batches(model, val_batches, BinaryLogLoss(), device=cuda_device)
    assert probs.dtype == np.float64
    assert probs.shape == (8,)
    assert probs.flags.c_contiguous
    assert np.all(np.isfinite(probs))
    assert np.all((probs >= 0.0) & (probs <= 1.0))
