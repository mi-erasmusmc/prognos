"""Candidates for the hyperparameter search, and suppression of small counts."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import pyarrow as pa
import pytest

import prognos as pg
from prognos._errors import DataError, SpecError
from prognos._export import suppress
from prognos._fitting import _set_aside, candidates, cross_validate, log_likelihood
from prognos._seeds import derive_seed
from prognos.extend import Estimator, Features, FittedEstimator, FittedStep, TrainingData
from prognos.preprocessing import PreprocessingStep

if TYPE_CHECKING:
    from numpy.typing import NDArray


def test_an_estimator_without_searches_is_its_only_candidate() -> None:
    estimator = pg.LogisticRegression(variance=0.1)
    options = candidates(estimator, pg.Tuning(), seed=0)
    assert [o.estimator for o in options] == [estimator]
    assert options[0].values == {}


def test_a_range_is_cut_into_points_that_include_both_ends() -> None:
    options = candidates(pg.LogisticRegression(), pg.Tuning(candidates=5), seed=0)
    values = [o.values["variance"] for o in options]
    assert len(values) == 5
    assert values[0] == pytest.approx(0.001) and values[-1] == pytest.approx(10.0)
    assert values == sorted(values)
    assert all(o.estimator.variance == o.values["variance"] for o in options)  # type: ignore[attr-defined]


def test_choices_are_tried_in_the_order_given() -> None:
    estimator = pg.LogisticRegression(variance=pg.Choice([1.0, 0.1, 0.01]))
    options = candidates(estimator, pg.Tuning(), seed=0)
    assert [o.values["variance"] for o in options] == [1.0, 0.1, 0.01]


def test_candidates_do_not_depend_on_anything_but_the_seed() -> None:
    estimator = pg.LogisticRegression()
    first = candidates(estimator, pg.Tuning(strategy="random", candidates=4), seed=7)
    again = candidates(estimator, pg.Tuning(strategy="random", candidates=4), seed=7)
    assert [o.values for o in first] == [o.values for o in again]


def _table() -> pa.Table:
    return pa.table(
        {
            "name": ["a", "b", "c", "d"],
            "count": pa.array([0, 3, 5, 200], type=pa.int64()),
            "other": pa.array([10, 10, 2, 10], type=pa.int64()),
            "mean": [0.0, 0.3, 0.5, 0.7],
        }
    )


def test_a_small_count_blanks_its_row_of_counts_and_dependents() -> None:
    out = suppress(_table(), counts=["count", "other"], dependents=["mean"], min_cell_count=5)
    assert out.column("count").to_pylist() == [0, None, None, 200]
    assert out.column("other").to_pylist() == [10, None, None, 10]
    assert out.column("mean").to_pylist() == [0.0, None, None, 0.7]
    assert out.column("name").to_pylist() == ["a", "b", "c", "d"]


def test_zero_is_not_a_small_count() -> None:
    out = suppress(_table(), counts=["count"], dependents=["mean"], min_cell_count=5)
    assert out.column("count").to_pylist()[0] == 0


def test_suppression_leaves_no_count_between_zero_and_the_minimum() -> None:
    for minimum in (2, 5, 11, 500):
        out = suppress(_table(), counts=["count", "other"], min_cell_count=minimum)
        for name in ("count", "other"):
            assert all(v is None or v == 0 or v >= minimum for v in out.column(name).to_pylist())


def test_a_minimum_of_one_or_zero_suppresses_nothing_and_a_negative_one_is_refused() -> None:
    assert suppress(_table(), counts=["count"], min_cell_count=1).equals(_table())
    assert suppress(_table(), counts=["count"], min_cell_count=0).equals(_table())
    with pytest.raises(SpecError, match="negative"):
        suppress(_table(), counts=["count"], min_cell_count=-1)


# --- Seeds: each step derives its own --------------------------------------------------

_SEEN: list[tuple[str, int]] = []


class _Recorded(FittedStep):
    def transform(self, features: Features) -> Features:
        return features

    def state(self) -> dict[str, object]:
        return {}


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class _RecordingStep(PreprocessingStep):
    def fit(self, training: TrainingData) -> FittedStep:
        _SEEN.append(("preprocessing", training.seed))
        return _Recorded()


class _Constant(FittedEstimator):
    def predict_risk(
        self, features: Features, *, horizons: Sequence[int] | None = None
    ) -> NDArray[np.float64]:
        return np.full(features.n_rows, 0.5)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class _RecordingEstimator(Estimator):
    validation_fraction: ClassVar[float] = 0.25

    def fit(self, training: TrainingData) -> FittedEstimator:
        _SEEN.append(("estimator", training.seed))
        assert training.validation is not None
        _SEEN.append(("validation", training.validation.seed))
        return _Constant()


def test_preprocessing_estimator_and_set_aside_rows_get_their_own_seeds() -> None:
    from scipy.sparse import csr_matrix

    n = 40
    reference = pa.table(
        {
            "covariate_id": pa.array([1], pa.int64()),
            "name": ["x"],
            "analysis": ["Demographics"],
            "concept_id": pa.array([0], pa.int64()),
            "is_binary": [True],
            "missing_means_zero": [True],
        }
    )
    features = Features.from_csr(
        csr_matrix(np.ones((n, 1))), reference, row_ids=np.arange(n, dtype=np.int64)
    )
    outcome = np.arange(n) % 4 == 0
    persons = np.repeat(np.arange(n // 2, dtype=np.int64), 2)
    folds = [np.arange(0, n // 2), np.arange(n // 2, n)]
    _SEEN.clear()
    cross_validate(
        candidates(_RecordingEstimator(), pg.Tuning(), seed=0),
        [_RecordingStep()],
        features,
        outcome,
        np.ones(n, dtype=np.int64),
        persons,
        folds,
        scorer=log_likelihood,
        seed=9,
        threads=1,
    )
    expected = []
    for k in range(2):
        expected += [
            ("preprocessing", derive_seed(9, f"fit.fold_{k}.preprocessing")),
            ("estimator", derive_seed(9, f"fit.fold_{k}.estimator")),
            ("validation", derive_seed(9, f"fit.fold_{k}.estimator")),
        ]
    assert _SEEN == expected
    assert len({seed for _, seed in _SEEN[:2]}) == 2


def test_rows_set_aside_for_early_stopping_are_whole_persons() -> None:
    persons = np.repeat(np.arange(30, dtype=np.int64), 3)
    keep, aside = _set_aside(persons, 0.2, derive_seed(1, "fit.fold_0.validation_rows"))
    assert not set(persons[keep].tolist()) & set(persons[aside].tolist())
    assert len(set(persons[aside].tolist())) == 6


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class _Fragile(Estimator):
    strength: float | pg.Choice[float] = 1.0

    def fit(self, training: TrainingData) -> FittedEstimator:
        if self.strength in self.breaks:
            raise DataError("this candidate cannot be fitted")
        return _Constant()

    breaks: tuple[float, ...] = (2.0,)


def test_a_candidate_that_cannot_be_fitted_is_scored_as_the_worst() -> None:
    from scipy.sparse import csr_matrix

    n = 20
    reference = pa.table({"covariate_id": pa.array([1], pa.int64())})
    features = Features.from_csr(
        csr_matrix(np.ones((n, 1))), reference, row_ids=np.arange(n, dtype=np.int64)
    )
    outcome = np.arange(n) % 4 == 0
    arguments = (
        [],
        features,
        outcome,
        np.ones(n, dtype=np.int64),
        np.arange(n, dtype=np.int64),
        [np.arange(0, n // 2), np.arange(n // 2, n)],
    )
    options = candidates(_Fragile(strength=pg.Choice([2.0, 1.0])), pg.Tuning(), seed=0)
    found = cross_validate(options, *arguments, scorer=log_likelihood, seed=1, threads=1)
    assert found.scores[0] == -np.inf and found.selected == 1
    # When no candidate can be fitted the error is raised.
    hopeless = candidates(
        _Fragile(strength=pg.Choice([2.0, 3.0]), breaks=(2.0, 3.0)), pg.Tuning(), seed=0
    )
    with pytest.raises(DataError, match="cannot be fitted"):
        cross_validate(hopeless, *arguments, scorer=log_likelihood, seed=1, threads=1)


def test_prior_scale_start_and_uni_modal_step() -> None:
    import math

    from scipy.sparse import csr_matrix

    from prognos._backends.cyclops import prior_scale_start
    from prognos._fitting import _quadratic_log_fit, _uni_modal_step

    rng = np.random.default_rng(7)
    base = (rng.random((80, 5)) < 0.2).astype(np.float64)
    padded = np.hstack([base, np.zeros((80, 15), dtype=np.float64)])
    m_base = csr_matrix(base)
    m_pad = csr_matrix(padded)

    s_lasso = prior_scale_start(m_base, "lasso")
    s_ridge = prior_scale_start(m_base, "ridge")
    assert s_lasso == pytest.approx(3.0 * s_ridge)
    assert prior_scale_start(m_pad, "lasso") == pytest.approx(s_lasso)
    assert prior_scale_start(csr_matrix((0, 4)), "ridge") == 1.0

    # Unimodal step: k=1 steps down unless already at floor, then steps up by sqrt(10).
    more1, nxt1, _ = _uni_modal_step(
        np.array([0.5]), np.array([-10.0]), np.array([1.0]), low=0.001, high=10.0
    )
    assert more1 and nxt1 == pytest.approx(0.05)

    more1_low, nxt1_low, _ = _uni_modal_step(
        np.array([0.01]), np.array([-10.0]), np.array([1.0]), low=0.01, high=10.0
    )
    assert more1_low and nxt1_low == pytest.approx(0.01 * math.sqrt(10.0))

    # k=2 moves right by up_step = sqrt(10) when x_1 beats x_0, else left by std_step = 10.
    more2_r, nxt2_r, _ = _uni_modal_step(
        np.array([0.05, 0.5]), np.array([-12.0, -10.0]), np.array([1.0, 1.0]), low=0.001, high=10.0
    )
    assert more2_r and nxt2_r == pytest.approx(0.5 * math.sqrt(10.0))

    more2_l, nxt2_l, _ = _uni_modal_step(
        np.array([0.05, 0.5]), np.array([-10.0, -12.0]), np.array([1.0, 1.0]), low=0.001, high=10.0
    )
    assert more2_l and nxt2_l == pytest.approx(0.005)

    # Interior bracket fits local 3-point quadratic (ignoring noisy far tail) and stays concave.
    xs = np.array([0.01, 0.05, 0.25, 10.0])
    ms = np.array([-20.0, -10.0, -14.0, -900.0])
    ss = np.array([1.0, 1.0, 1.0, 1.0])
    more_int, nxt_int, _ = _uni_modal_step(xs, ms, ss, low=0.001, high=10.0, local_fit=True)
    c0, c1, c2 = _quadratic_log_fit(xs[:3], ms[:3], ss[:3])
    assert c2 < 0.0 and math.isfinite(c0)
    expected_x = math.exp(-c1 / (2.0 * c2))
    assert nxt_int == pytest.approx(expected_x)
    assert 0.01 <= nxt_int <= 0.25
    assert isinstance(more_int, bool)

    # Flat / convex triple stops cleanly at best without extrapolating (middle tried first).
    more_flat, nxt_flat, _ = _uni_modal_step(
        np.array([0.1, 0.01, 1.0]),
        np.array([-10.0, -10.0, -10.0]),
        np.array([0.5, 0.5, 0.5]),
        low=0.001,
        high=10.0,
    )
    assert not more_flat and nxt_flat == pytest.approx(0.1)

    more_convex, nxt_convex, _ = _uni_modal_step(
        np.array([0.001, 0.01, 0.1, 1.0]),
        np.array([-11.0, -12.0, -10.0, -13.0]),
        np.array([1.0, 1.0, 1.0, 1.0]),
        low=0.001,
        high=10.0,
        local_fit=False,
    )
    assert isinstance(more_convex, bool) and nxt_convex > 0.0
