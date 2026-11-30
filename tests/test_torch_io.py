"""Unit and adversarial tampering tests for pickle-free PyTorch safetensors persistence."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pytest

from prognos._backends._torch_types import FORMAT_NAME, TorchModelConfig
from prognos._backends.torch_io import (
    load_torch_estimator,
    save_torch_estimator,
    validate_and_load_state_dict,
)
from prognos._engine.parquet import write_parquet
from prognos._errors import DataError

if TYPE_CHECKING:
    import torch as torch_mod

pytestmark = pytest.mark.torch


def _mlp_config(*, n_features: int = 3, constant_risk: float | None = None) -> TorchModelConfig:
    return TorchModelConfig(
        arch="mlp",
        n_features=n_features,
        params={
            "layers": 2,
            "hidden_size": 8,
            "embedding_size": 4,
            "dropout": 0.1,
        },
        batch_size=32,
        device="cpu",
        has_temporal_events=False,
        constant_risk=constant_risk,
    )


def _tiny_module(in_features: int = 3, hidden: int = 4) -> torch_mod.nn.Sequential:
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    return torch.nn.Sequential(
        torch.nn.Linear(in_features, hidden),
        torch.nn.ReLU(),
        torch.nn.Linear(hidden, 1),
    )


def _save_valid_estimator(tmp_path: Path) -> tuple[Path, TorchModelConfig, torch_mod.nn.Sequential]:
    target = tmp_path / "est"
    config = _mlp_config(n_features=3)
    cov_ids = np.array([101, 205, 309], dtype=np.int64)
    module = _tiny_module(in_features=3, hidden=4)
    save_torch_estimator(
        target,
        config=config,
        covariate_ids=cov_ids,
        state_dict=module.state_dict(),
    )
    return target, config, module


def test_source_uses_zero_pickle_and_zero_torch_save_or_load() -> None:
    source_path = (
        Path(__file__).resolve().parent.parent / "src" / "prognos" / "_backends" / "torch_io.py"
    )
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "pickle"
                assert not alias.name.startswith("pickle.")
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "pickle"
            assert not (node.module or "").startswith("pickle.")
        elif isinstance(node, ast.Attribute):
            if node.attr in ("save", "load") and isinstance(node.value, ast.Name):
                assert node.value.id != "torch"


def test_roundtrip_safetensors_and_zero_pickle_files(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors")

    target, config, module = _save_valid_estimator(tmp_path)

    files = {p.name for p in target.iterdir()}
    assert files == {"estimator.json", "config.json", "covariates.parquet", "weights.safetensors"}
    assert not any(p.suffix.lower() in {".pkl", ".pickle", ".pt", ".pth"} for p in target.iterdir())

    header = json.loads((target / "estimator.json").read_text(encoding="utf-8"))
    assert header == {
        "format": FORMAT_NAME,
        "arch": "mlp",
        "n_features": 3,
        "has_temporal_events": False,
        "constant_risk": None,
        "torch_version": str(torch.__version__),
        "safetensors_version": str(safetensors.__version__),
    }

    loaded_config, loaded_ids, loaded_state = load_torch_estimator(target)
    assert loaded_config == config
    assert loaded_ids.dtype == np.int64
    assert np.array_equal(loaded_ids, np.array([101, 205, 309], dtype=np.int64))
    assert loaded_state is not None
    assert set(loaded_state) == set(module.state_dict())
    for key, expected in module.state_dict().items():
        actual = loaded_state[key]
        assert actual.device.type == "cpu"
        assert torch.equal(actual, expected.cpu())

    rebuilt = _tiny_module(in_features=3, hidden=4)
    with torch.no_grad():
        for param in rebuilt.parameters():
            param.zero_()
    validate_and_load_state_dict(rebuilt, loaded_state, source=target)
    probe = torch.tensor([[1.0, -0.5, 2.0]], dtype=torch.float32)
    assert torch.equal(rebuilt(probe), module(probe))


def test_roundtrip_zero_covariate_constant_risk(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")

    target = tmp_path / "zero_cov"
    config = TorchModelConfig(
        arch="resnet",
        n_features=0,
        params={
            "blocks": 2,
            "hidden_size": 16,
            "hidden_factor": 2,
            "embedding_size": 8,
            "residual_dropout": 0.1,
            "hidden_dropout": 0.2,
        },
        batch_size=16,
        device="cpu",
        has_temporal_events=False,
        constant_risk=0.1875,
    )
    save_torch_estimator(
        target,
        config=config,
        covariate_ids=np.array([], dtype=np.int64),
        state_dict=None,
    )

    files = {p.name for p in target.iterdir()}
    assert files == {"estimator.json", "config.json", "covariates.parquet"}
    assert not (target / "weights.safetensors").exists()

    loaded_config, loaded_ids, loaded_state = load_torch_estimator(target)
    assert loaded_config == config
    assert loaded_config.constant_risk == 0.1875
    assert loaded_ids.dtype == np.int64
    assert loaded_ids.size == 0
    assert loaded_state is None


def test_roundtrip_non_contiguous_and_shared_storage_tensors(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")

    target = tmp_path / "shared"
    config = _mlp_config(n_features=2)
    base = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    state_dict = {
        "a": base.t(),  # non-contiguous view
        "b": base,  # shares storage with "a"
    }
    save_torch_estimator(
        target,
        config=config,
        covariate_ids=np.array([10, 20], dtype=np.int64),
        state_dict=state_dict,
    )
    _, _, loaded = load_torch_estimator(target)
    assert loaded is not None
    assert torch.equal(loaded["a"], base.t().contiguous())
    assert torch.equal(loaded["b"], base)


def test_save_validation_guards(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")

    config = _mlp_config(n_features=2)
    good_state = {"w": torch.ones((2, 2), dtype=torch.float32)}

    # Duplicate covariate ids
    with pytest.raises(DataError, match="duplicate"):
        save_torch_estimator(
            tmp_path / "dup",
            config=config,
            covariate_ids=np.array([5, 5], dtype=np.int64),
            state_dict=good_state,
        )
    assert not (tmp_path / "dup").exists()

    # Wrong length & 2D array & non-integer dtype
    with pytest.raises(DataError, match="length"):
        save_torch_estimator(
            tmp_path / "len",
            config=config,
            covariate_ids=np.array([1, 2, 3], dtype=np.int64),
            state_dict=good_state,
        )
    with pytest.raises(DataError, match="one-dimensional"):
        save_torch_estimator(
            tmp_path / "2d",
            config=config,
            covariate_ids=np.array([[1, 2]], dtype=np.int64),
            state_dict=good_state,
        )
    with pytest.raises(DataError, match="integer"):
        save_torch_estimator(
            tmp_path / "float_ids",
            config=config,
            covariate_ids=np.array([1.0, 2.0]),  # type: ignore[arg-type]
            state_dict=good_state,
        )

    # Missing / empty state_dict when n_features > 0
    for bad_state in (None, {}):
        with pytest.raises(DataError, match="non-empty state_dict"):
            save_torch_estimator(
                tmp_path / "empty_state",
                config=config,
                covariate_ids=np.array([1, 2], dtype=np.int64),
                state_dict=bad_state,
            )

    # Non-finite weight tensor
    with pytest.raises(DataError, match="NaN or Inf"):
        save_torch_estimator(
            tmp_path / "nan_state",
            config=config,
            covariate_ids=np.array([1, 2], dtype=np.int64),
            state_dict={"w": torch.tensor([1.0, float("nan")], dtype=torch.float32)},
        )

    # Non-floating weight tensor
    with pytest.raises(DataError, match="non-floating"):
        save_torch_estimator(
            tmp_path / "int_state",
            config=config,
            covariate_ids=np.array([1, 2], dtype=np.int64),
            state_dict={"w": torch.tensor([1, 2], dtype=torch.int64)},
        )

    # Zero-covariate model missing constant_risk or carrying weights
    with pytest.raises(DataError, match="constant_risk"):
        save_torch_estimator(
            tmp_path / "zero_no_risk",
            config=_mlp_config(n_features=0, constant_risk=None),
            covariate_ids=np.array([], dtype=np.int64),
            state_dict=None,
        )
    with pytest.raises(DataError, match="must not provide tensor weights"):
        save_torch_estimator(
            tmp_path / "zero_with_weights",
            config=_mlp_config(n_features=0, constant_risk=0.2),
            covariate_ids=np.array([], dtype=np.int64),
            state_dict=good_state,
        )


def test_tampered_estimator_json(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")

    # Missing estimator.json
    empty_dir = tmp_path / "missing"
    empty_dir.mkdir()
    with pytest.raises(DataError, match=r"estimator\.json"):
        load_torch_estimator(empty_dir)

    # Corrupt JSON syntax
    target, _, _ = _save_valid_estimator(tmp_path / "corrupt")
    (target / "estimator.json").write_text("{not-json", encoding="utf-8")
    with pytest.raises(DataError, match=r"estimator\.json"):
        load_torch_estimator(target)

    # Non-object JSON
    target2, _, _ = _save_valid_estimator(tmp_path / "list_json")
    (target2 / "estimator.json").write_text("[1, 2, 3]\n", encoding="utf-8")
    with pytest.raises(DataError, match="not a JSON object"):
        load_torch_estimator(target2)

    # Non-finite JSON constant (NaN)
    target3, _, _ = _save_valid_estimator(tmp_path / "nan_json")
    raw = (target3 / "estimator.json").read_text(encoding="utf-8").replace("null", "NaN")
    (target3 / "estimator.json").write_text(raw, encoding="utf-8")
    with pytest.raises(DataError, match=r"estimator\.json"):
        load_torch_estimator(target3)

    # Bad format kind / major / minor version
    for idx, bad_format in enumerate(
        ("prognos.xgboost/1.0", "prognos.safetensors/2.0", "prognos.safetensors/1.1", "bad")
    ):
        t_dir, _, _ = _save_valid_estimator(tmp_path / f"fmt_{idx}")
        hdr = json.loads((t_dir / "estimator.json").read_text(encoding="utf-8"))
        hdr["format"] = bad_format
        (t_dir / "estimator.json").write_text(json.dumps(hdr), encoding="utf-8")
        with pytest.raises(DataError):
            load_torch_estimator(t_dir)


@pytest.mark.parametrize("filename", ["evil.pkl", "evil.pickle", "weights.pt", "model.pth"])
def test_forbidden_pickle_or_checkpoint_files_rejected(tmp_path: Path, filename: str) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")

    target, _, _ = _save_valid_estimator(tmp_path)
    (target / filename).write_bytes(b"not-allowed")
    with pytest.raises(DataError, match="forbidden pickle"):
        load_torch_estimator(target)


@pytest.mark.parametrize(
    ("field", "tampered_value"),
    [
        ("arch", "resnet"),
        ("n_features", 4),
        ("n_features", True),
        ("has_temporal_events", True),
        ("has_temporal_events", 0),
        ("constant_risk", 0.5),
    ],
)
def test_tampered_header_disagrees_with_config(
    tmp_path: Path, field: str, tampered_value: object
) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")

    target, _, _ = _save_valid_estimator(tmp_path)
    hdr = json.loads((target / "estimator.json").read_text(encoding="utf-8"))
    hdr[field] = tampered_value
    (target / "estimator.json").write_text(json.dumps(hdr), encoding="utf-8")
    with pytest.raises(DataError, match=r"disagrees with config\.json"):
        load_torch_estimator(target)


def test_tampered_zero_feature_constant_risk_mismatch(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")

    target = tmp_path / "zero_mismatch"
    save_torch_estimator(
        target,
        config=_mlp_config(n_features=0, constant_risk=0.25),
        covariate_ids=np.array([], dtype=np.int64),
        state_dict=None,
    )
    hdr = json.loads((target / "estimator.json").read_text(encoding="utf-8"))
    hdr["constant_risk"] = 0.75
    (target / "estimator.json").write_text(json.dumps(hdr), encoding="utf-8")
    with pytest.raises(DataError, match=r"disagrees with config\.json"):
        load_torch_estimator(target)


def test_tampered_config_json(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")

    # Missing config.json
    t_miss, _, _ = _save_valid_estimator(tmp_path / "miss_cfg")
    (t_miss / "config.json").unlink()
    with pytest.raises(DataError, match=r"config\.json"):
        load_torch_estimator(t_miss)

    # Unknown key in config.json
    t_unk, _, _ = _save_valid_estimator(tmp_path / "unk_cfg")
    cfg = json.loads((t_unk / "config.json").read_text(encoding="utf-8"))
    cfg["unexpected_key"] = 123
    (t_unk / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(DataError, match="unexpected or missing keys"):
        load_torch_estimator(t_unk)

    # Transformer token_size indivisible by heads
    t_tr, _, _ = _save_valid_estimator(tmp_path / "bad_tr")
    tr_cfg = {
        "arch": "transformer",
        "n_features": 3,
        "params": {
            "blocks": 1,
            "token_size": 10,
            "heads": 3,
            "max_events": 16,
            "attention_dropout": 0.1,
            "feedforward_dropout": 0.1,
        },
        "batch_size": 16,
        "device": "cpu",
        "has_temporal_events": True,
        "constant_risk": None,
    }
    (t_tr / "config.json").write_text(json.dumps(tr_cfg), encoding="utf-8")
    hdr = json.loads((t_tr / "estimator.json").read_text(encoding="utf-8"))
    hdr["arch"] = "transformer"
    hdr["has_temporal_events"] = True
    (t_tr / "estimator.json").write_text(json.dumps(hdr), encoding="utf-8")
    with pytest.raises(DataError, match="token_size not divisible by heads"):
        load_torch_estimator(t_tr)


def test_tampered_covariates_parquet(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")

    # Null covariate_id
    t_null, _, _ = _save_valid_estimator(tmp_path / "null_cov")
    write_parquet(
        pa.table({"covariate_id": pa.array([101, None, 309], type=pa.int64())}),
        t_null / "covariates.parquet",
    )
    with pytest.raises(DataError, match="covariates do not match"):
        load_torch_estimator(t_null)

    # Duplicate covariate_id
    t_dup, _, _ = _save_valid_estimator(tmp_path / "dup_cov")
    write_parquet(
        pa.table({"covariate_id": pa.array([101, 101, 309], type=pa.int64())}),
        t_dup / "covariates.parquet",
    )
    with pytest.raises(DataError, match="covariates do not match"):
        load_torch_estimator(t_dup)

    # Wrong row count
    t_cnt, _, _ = _save_valid_estimator(tmp_path / "cnt_cov")
    write_parquet(
        pa.table({"covariate_id": pa.array([101, 205], type=pa.int64())}),
        t_cnt / "covariates.parquet",
    )
    with pytest.raises(DataError, match="covariates do not match"):
        load_torch_estimator(t_cnt)

    # Float Arrow type
    t_flt, _, _ = _save_valid_estimator(tmp_path / "flt_cov")
    write_parquet(
        pa.table({"covariate_id": pa.array([101.0, 205.0, 309.0], type=pa.float64())}),
        t_flt / "covariates.parquet",
    )
    with pytest.raises(DataError, match="covariates do not match"):
        load_torch_estimator(t_flt)

    # Missing covariate_id column
    t_col, _, _ = _save_valid_estimator(tmp_path / "col_cov")
    write_parquet(
        pa.table({"other_id": pa.array([101, 205, 309], type=pa.int64())}),
        t_col / "covariates.parquet",
    )
    with pytest.raises(DataError, match="covariates do not match"):
        load_torch_estimator(t_col)


def test_tampered_weights_safetensors(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    st = pytest.importorskip("safetensors.torch")

    # Missing weights.safetensors
    t_miss, _, _ = _save_valid_estimator(tmp_path / "miss_w")
    (t_miss / "weights.safetensors").unlink()
    with pytest.raises(DataError, match=r"no weights\.safetensors"):
        load_torch_estimator(t_miss)

    # Directory in place of weights.safetensors
    t_dir, _, _ = _save_valid_estimator(tmp_path / "dir_w")
    (t_dir / "weights.safetensors").unlink()
    (t_dir / "weights.safetensors").mkdir()
    with pytest.raises(DataError, match="unexpected files or subdirectories"):
        load_torch_estimator(t_dir)

    # Corrupt safetensors bytes
    t_corrupt, _, _ = _save_valid_estimator(tmp_path / "corrupt_w")
    (t_corrupt / "weights.safetensors").write_bytes(b"corrupt-safetensors-bytes")
    with pytest.raises(DataError, match="could not be loaded"):
        load_torch_estimator(t_corrupt)

    # NaN weight tensor injected into weights.safetensors
    t_nan, _, mod = _save_valid_estimator(tmp_path / "nan_w")
    bad_state = {k: v.clone() for k, v in mod.state_dict().items()}
    first_key = next(iter(bad_state))
    bad_state[first_key].view(-1)[0] = float("nan")
    st.save_file(bad_state, str(t_nan / "weights.safetensors"))
    with pytest.raises(DataError, match="NaN or Inf"):
        load_torch_estimator(t_nan)

    # Inf weight tensor injected into weights.safetensors
    t_inf, _, mod2 = _save_valid_estimator(tmp_path / "inf_w")
    inf_state = {k: v.clone() for k, v in mod2.state_dict().items()}
    inf_state[next(iter(inf_state))].view(-1)[0] = float("inf")
    st.save_file(inf_state, str(t_inf / "weights.safetensors"))
    with pytest.raises(DataError, match="NaN or Inf"):
        load_torch_estimator(t_inf)

    # Non-floating tensor injected into weights.safetensors
    t_int, _, _ = _save_valid_estimator(tmp_path / "int_w")
    st.save_file(
        {"0.weight": torch.ones((4, 3), dtype=torch.int64)}, str(t_int / "weights.safetensors")
    )
    with pytest.raises(DataError, match="invalid dtype"):
        load_torch_estimator(t_int)

    # Empty safetensors archive
    t_empty, _, _ = _save_valid_estimator(tmp_path / "empty_w")
    st.save_file({}, str(t_empty / "weights.safetensors"))
    with pytest.raises(DataError, match="archive is empty"):
        load_torch_estimator(t_empty)


def test_validate_and_load_state_dict_guards(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")

    module = _tiny_module(in_features=3, hidden=4)
    original_weights = {k: v.clone() for k, v in module.state_dict().items()}
    source = tmp_path / "est"

    # Missing key
    missing_state = dict(original_weights)
    missing_state.pop("2.bias")
    with pytest.raises(DataError, match="module keys"):
        validate_and_load_state_dict(module, missing_state, source=source)

    # Extra unexpected key
    extra_state = dict(original_weights)
    extra_state["extra.weight"] = torch.ones((2, 2), dtype=torch.float32)
    with pytest.raises(DataError, match="module keys"):
        validate_and_load_state_dict(module, extra_state, source=source)

    # Mismatched tensor shape raises BEFORE load_state_dict is called
    bad_shape_state = {k: v.clone() for k, v in original_weights.items()}
    bad_shape_state["0.weight"] = torch.ones((5, 3), dtype=torch.float32)

    called = False
    real_load = module.load_state_dict

    def _spy_load(*args: object, **kwargs: object) -> object:
        nonlocal called
        called = True
        return real_load(*args, **kwargs)

    module.load_state_dict = _spy_load  # type: ignore[method-assign]
    with pytest.raises(DataError, match="wrong tensor shape"):
        validate_and_load_state_dict(module, bad_shape_state, source=source)
    assert not called
    for key, orig in original_weights.items():
        assert torch.equal(module.state_dict()[key], orig)


def test_load_rejects_nested_forbidden_subdirs_and_unexpected_files(tmp_path: Path) -> None:
    nested_dir = tmp_path / "nested_pkl"
    nested_dir.mkdir()
    target, _, _ = _save_valid_estimator(nested_dir)
    (target / "sub").mkdir()
    (target / "sub" / "evil.pkl").write_bytes(b"bad")
    with pytest.raises(DataError, match="forbidden pickle"):
        load_torch_estimator(target)

    extra_dir = tmp_path / "extra_file"
    extra_dir.mkdir()
    target_extra, _, _ = _save_valid_estimator(extra_dir)
    (target_extra / "extra.joblib").write_bytes(b"extra")
    with pytest.raises(DataError, match="unexpected files"):
        load_torch_estimator(target_extra)

    subdir_case = tmp_path / "subdir_case"
    subdir_case.mkdir()
    target_sub, _, _ = _save_valid_estimator(subdir_case)
    (target_sub / "sub").mkdir()
    (target_sub / "sub" / "notes.txt").write_text("hi", encoding="utf-8")
    with pytest.raises(DataError, match="unexpected files"):
        load_torch_estimator(target_sub)


def test_load_rejects_symlinks_for_directory_and_artifacts(tmp_path: Path) -> None:
    base = tmp_path / "base"
    base.mkdir()
    target, _, _ = _save_valid_estimator(base)

    dir_link = tmp_path / "estimator_symlink"
    dir_link.symlink_to(target, target_is_directory=True)
    with pytest.raises(DataError, match="symlink"):
        load_torch_estimator(dir_link)

    for filename in ("estimator.json", "config.json", "covariates.parquet", "weights.safetensors"):
        case_dir = tmp_path / f"symlink_{filename.replace('.', '_')}"
        case_dir.mkdir()
        case_target, _, _ = _save_valid_estimator(case_dir)
        outside = tmp_path / f"outside_{filename}"
        outside.write_bytes((case_target / filename).read_bytes())
        (case_target / filename).unlink()
        (case_target / filename).symlink_to(outside)
        with pytest.raises(DataError, match="symlink"):
            load_torch_estimator(case_target)


def test_zero_covariate_model_rejects_stray_weights_file(tmp_path: Path) -> None:
    target = tmp_path / "zero_cov"
    save_torch_estimator(
        target,
        config=_mlp_config(n_features=0, constant_risk=0.25),
        covariate_ids=np.empty(0, dtype=np.int64),
        state_dict=None,
    )
    (target / "weights.safetensors").write_bytes(b"stray")
    with pytest.raises(DataError, match=r"unexpected weights\.safetensors"):
        load_torch_estimator(target)
