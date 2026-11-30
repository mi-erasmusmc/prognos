"""Tests for fast/slow test selection and cross-worker session fixture caching."""

from __future__ import annotations

import types
from pathlib import Path
from typing import Any

import pytest

import prognos as pg
import tests.conftest as conftest_mod
from prognos._analysis.study import _Failure


def _fake_config(
    *,
    runslow: bool = False,
    markexpr: str = "",
    keyword: str = "",
    args: tuple[str, ...] = (),
    invocation_args: tuple[str, ...] = (),
) -> Any:  # noqa: ANN401
    option = types.SimpleNamespace(markexpr=markexpr, keyword=keyword)
    invocation_params = types.SimpleNamespace(args=invocation_args)

    def getoption(name: str, default: object = False) -> object:
        if name == "--runslow":
            return runslow
        return default

    return types.SimpleNamespace(
        getoption=getoption,
        option=option,
        args=args,
        invocation_params=invocation_params,
    )


def test_should_run_slow_selection_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CI", raising=False)
    assert not conftest_mod._should_run_slow(_fake_config())
    assert not conftest_mod._should_run_slow(_fake_config(markexpr="not slow"))
    assert not conftest_mod._should_run_slow(_fake_config(markexpr="not (ohdsi_servers or slow)"))
    assert not conftest_mod._should_run_slow(
        _fake_config(args=("tests/test_study.py",), invocation_args=("tests/test_study.py",))
    )

    assert conftest_mod._should_run_slow(_fake_config(runslow=True))
    assert conftest_mod._should_run_slow(_fake_config(markexpr="slow"))
    assert conftest_mod._should_run_slow(_fake_config(markexpr="cyclops and slow"))
    assert conftest_mod._should_run_slow(_fake_config(keyword="journey_3"))
    assert conftest_mod._should_run_slow(
        _fake_config(args=("tests/test_study.py::test_journey_3_runs_end_to_end",))
    )
    assert conftest_mod._should_run_slow(
        _fake_config(invocation_args=("tests/test_study.py::test_journey_3_runs_end_to_end",))
    )

    monkeypatch.setenv("CI", "true")
    assert conftest_mod._should_run_slow(_fake_config())


def test_cached_text_runs_builder_once(tmp_path: Path) -> None:
    calls = 0

    def _build() -> str:
        nonlocal calls
        calls += 1
        return "<html>cached</html>"

    first = conftest_mod._cached_text(tmp_path, "sample_html", _build)
    second = conftest_mod._cached_text(tmp_path, "sample_html", _build)
    assert first == "<html>cached</html>"
    assert second == first
    assert calls == 1


def test_save_and_load_study_result_round_trips_failures(tmp_path: Path) -> None:
    failure = _Failure(
        analysis="validation_3",
        database="Synthea",
        stage="extract",
        error="CohortError",
        message="cohort 999 missing",
        kind="validation",
    )
    study = pg.StudyResult._create(
        name="study",
        developments=[],
        failures=[failure],
        validations=[],
        identity="abc123",
        min_cell_count=7,
    )
    folder = tmp_path / "saved_study"
    conftest_mod._save_study_result(study, folder)
    loaded = conftest_mod._load_study_result(folder)
    assert loaded._name == "study"
    assert loaded._identity == "abc123"
    assert loaded._min_cell_count == 7
    assert loaded._failures == (failure,)
    assert loaded.failures.to_pylist() == study.failures.to_pylist()
