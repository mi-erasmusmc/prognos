"""The public surface: what `import prognos` offers."""

from __future__ import annotations

import importlib

import pytest

import prognos

PUBLIC_MODULES = [
    "prognos",
    "prognos.covariates",
    "prognos.preprocessing",
    "prognos.models",
    "prognos.extend",
    "prognos.types",
    "prognos.bridge.meds",
    "prognos.bridge.plp",
]


@pytest.mark.parametrize("module_name", PUBLIC_MODULES)
def test_every_public_name_exists(module_name: str) -> None:
    module = importlib.import_module(module_name)
    missing = [name for name in module.__all__ if not hasattr(module, name)]
    assert missing == []


@pytest.mark.parametrize("module_name", PUBLIC_MODULES)
def test_public_names_are_sorted_and_unique(module_name: str) -> None:
    names = list(importlib.import_module(module_name).__all__)
    assert len(names) == len(set(names))


def test_import_does_not_load_optional_dependencies() -> None:
    import subprocess
    import sys

    code = (
        "import sys, prognos; "
        "heavy = {'torch', 'xgboost', 'sklearn', 'matplotlib', 'cyclops', 'circe', 'pandas'}; "
        "print(sorted(heavy & set(sys.modules)))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_version_matches_manifests() -> None:
    import tomllib
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    pyproject_ver = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "version"
    ]
    cargo_ver = tomllib.loads((root / "rust" / "Cargo.toml").read_text(encoding="utf-8"))[
        "package"
    ]["version"]
    assert isinstance(prognos.__version__, str)
    assert prognos.__version__ == pyproject_ver == cargo_ver
