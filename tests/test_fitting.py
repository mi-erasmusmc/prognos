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
    from scipy.sparse import csr_array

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
        csr_array(np.ones((n, 1))), reference, row_ids=np.arange(n, dtype=np.int64)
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
    from scipy.sparse import csr_array

    n = 20
    reference = pa.table({"covariate_id": pa.array([1], pa.int64())})
    features = Features.from_csr(
        csr_array(np.ones((n, 1))), reference, row_ids=np.arange(n, dtype=np.int64)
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

    from scipy.sparse import csr_array

    from prognos._backends.cyclops import prior_scale_start
    from prognos._fitting import _quadratic_log_fit, _uni_modal_step

    rng = np.random.default_rng(7)
    base = (rng.random((80, 5)) < 0.2).astype(np.float64)
    padded = np.hstack([base, np.zeros((80, 15), dtype=np.float64)])
    m_base = csr_array(base)
    m_pad = csr_array(padded)

    s_lasso = prior_scale_start(m_base, "lasso")
    s_ridge = prior_scale_start(m_base, "ridge")
    assert s_lasso == pytest.approx(3.0 * s_ridge)
    assert prior_scale_start(m_pad, "lasso") == pytest.approx(s_lasso)
    assert prior_scale_start(csr_array((0, 4)), "ridge") == 1.0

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


def _repeated_encounter_single_pos_person_cv_fixture() -> tuple[
    Features,
    NDArray[np.bool_],
    NDArray[np.int64],
    NDArray[np.int64],
    list[NDArray[np.int64]],
]:
    """Build a 2-fold repeated-encounter cohort where each fold has 1 positive person (3 rows)."""
    from scipy.sparse import csr_array

    rng = np.random.default_rng(123)
    # Fold 0 (rows 0..19): person 0 (3 positive rows) + persons 10..17 (17 negative rows)
    # Fold 1 (rows 20..39): person 1 (3 positive rows) + persons 20..27 (17 negative rows)
    fold0_persons = np.array(
        [0, 0, 0, 10, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16, 17, 17],
        dtype=np.int64,
    )
    fold1_persons = np.array(
        [1, 1, 1, 20, 20, 20, 21, 21, 22, 22, 23, 23, 24, 24, 25, 25, 26, 26, 27, 27],
        dtype=np.int64,
    )
    persons = np.concatenate([fold0_persons, fold1_persons])
    n = int(persons.size)
    outcome = np.zeros(n, dtype=np.bool_)
    outcome[[0, 1, 2, 20, 21, 22]] = True
    days = np.full(n, 365, dtype=np.int64)
    X = rng.binomial(1, 0.4, size=(n, 4)).astype(np.float64)
    X[outcome, 0] = 1.0
    reference = pa.table(
        {
            "covariate_id": pa.array([1, 2, 3, 4], pa.int64()),
            "name": ["x1", "x2", "x3", "x4"],
            "analysis": ["bin"] * 4,
            "concept_id": pa.array([1, 2, 3, 4], pa.int64()),
            "is_binary": pa.array([True] * 4, pa.bool_()),
            "missing_means_zero": pa.array([True] * 4, pa.bool_()),
        }
    )
    features = Features.from_csr(
        csr_array(X),
        reference,
        row_ids=np.arange(n, dtype=np.int64),
    )
    folds = [np.arange(0, 20, dtype=np.int64), np.arange(20, 40, dtype=np.int64)]
    return features, outcome, days, persons, folds


def test_cross_validate_propagates_person_ids_with_and_without_validation_split() -> None:
    from scipy.sparse import csr_array

    recorded: list[
        tuple[NDArray[np.int64], NDArray[np.int64] | None, NDArray[np.int64] | None]
    ] = []

    @dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
    class _PersonRecordingEstimator(Estimator):
        validation_fraction: ClassVar[float] = 0.25

        def fit(self, training: TrainingData) -> FittedEstimator:
            val_pids = None if training.validation is None else training.validation.person_ids
            recorded.append(
                (
                    training.features.row_ids.copy(),
                    None if training.person_ids is None else training.person_ids.copy(),
                    None if val_pids is None else val_pids.copy(),
                )
            )
            if training.validation is not None:
                assert training.person_ids is not None
                assert training.validation.person_ids is not None
                assert training.person_ids.shape == (training.features.n_rows,)
                assert training.validation.person_ids.shape == (
                    training.validation.features.n_rows,
                )
                assert not (
                    set(training.person_ids.tolist()) & set(training.validation.person_ids.tolist())
                )
            return _Constant()

    # Case 1: Enough positive & negative people per fold -> validation split is non-empty.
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
        csr_array(np.ones((n, 1))), reference, row_ids=np.arange(n, dtype=np.int64)
    )
    persons = np.repeat(np.arange(n // 2, dtype=np.int64), 2)
    outcome = persons % 4 == 0
    folds = [np.arange(0, n // 2, dtype=np.int64), np.arange(n // 2, n, dtype=np.int64)]
    recorded.clear()
    cross_validate(
        candidates(_PersonRecordingEstimator(), pg.Tuning(), seed=0),
        [],
        features,
        outcome,
        np.ones(n, dtype=np.int64),
        persons,
        folds,
        scorer=log_likelihood,
        seed=5,
        threads=1,
    )
    assert len(recorded) == 2
    for row_ids, train_pids, val_pids in recorded:
        assert train_pids is not None and val_pids is not None
        np.testing.assert_array_equal(train_pids, persons[row_ids])

    # Case 2: Only 1 positive person (with repeated entries) per fold -> _set_aside returns empty.
    f2, y2, d2, p2, folds2 = _repeated_encounter_single_pos_person_cv_fixture()
    recorded.clear()
    cross_validate(
        candidates(_PersonRecordingEstimator(), pg.Tuning(), seed=0),
        [],
        f2,
        y2,
        d2,
        p2,
        folds2,
        scorer=log_likelihood,
        seed=5,
        threads=1,
    )
    assert len(recorded) == 2
    for row_ids, train_pids, val_pids in recorded:
        assert val_pids is None
        assert train_pids is not None
        np.testing.assert_array_equal(train_pids, p2[row_ids])


def test_cross_validate_xgboost_empty_set_aside_never_splits_patient_across_bags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("xgboost")
    import prognos._backends.boosting as boosting_mod

    features, outcome, days, persons, folds = _repeated_encounter_single_pos_person_cv_fixture()
    for k, held in enumerate(folds):
        fitting = np.setdiff1d(np.arange(features.n_rows, dtype=np.int64), held)
        _, aside = _set_aside(
            persons[fitting],
            0.1,
            derive_seed(11, f"fit.fold_{k}.validation_rows"),
            outcome=outcome[fitting],
        )
        assert aside.size == 0

    seen_person_ids: list[NDArray[np.int64] | None] = []
    bag_counts: list[int] = []
    platt_params: list[tuple[float, float] | None] = []
    bag_splits_returned: list[int] = []

    orig_bag_folds = boosting_mod._person_stratified_bag_folds
    orig_fit = boosting_mod.fit_boosting

    def _spy_bag_folds(
        y: NDArray[np.bool_],
        pids: NDArray[np.int64] | None,
        n_folds: int,
        seed: int,
    ) -> list[tuple[NDArray[np.int64], NDArray[np.int64]]]:
        splits = orig_bag_folds(y, pids, n_folds, seed)
        bag_splits_returned.append(len(splits))
        return splits

    def _spy_fit(
        spec: pg.XGBoost,
        training: TrainingData,
        **kwargs: object,
    ) -> boosting_mod.BoostingFitted:
        seen_person_ids.append(training.person_ids)
        fitted = orig_fit(spec, training, **kwargs)  # type: ignore[arg-type]
        bag_counts.append(fitted.n_bags)
        platt_params.append(fitted.platt_calibration)
        return fitted

    monkeypatch.setattr(boosting_mod, "_person_stratified_bag_folds", _spy_bag_folds)
    monkeypatch.setattr(boosting_mod, "fit_boosting", _spy_fit)

    est = pg.XGBoost(n_trees=5, max_depth=3, learning_rate=0.1, reg_lambda=1.0)
    assert est.bagging_folds == 5 and est.calibrate == "platt"
    found = cross_validate(
        candidates(est, pg.Tuning(), seed=0),
        [],
        features,
        outcome,
        days,
        persons,
        folds,
        scorer=log_likelihood,
        seed=11,
        threads=1,
    )
    assert len(seen_person_ids) == 2
    for k, pids in enumerate(seen_person_ids):
        fitting = np.setdiff1d(np.arange(features.n_rows, dtype=np.int64), folds[k])
        assert pids is not None
        np.testing.assert_array_equal(pids, persons[fitting])
    assert bag_splits_returned == [0, 0]
    assert bag_counts == [1, 1]
    assert platt_params == [None, None]
    assert bool(np.all(np.isfinite(found.risk)))
    assert bool(np.all((found.risk >= 0.0) & (found.risk <= 1.0)))


def test_cross_validate_lightgbm_empty_set_aside_never_splits_patient_across_bags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("lightgbm")
    import prognos._backends.lightgbm as lgb_mod

    features, outcome, days, persons, folds = _repeated_encounter_single_pos_person_cv_fixture()
    seen_person_ids: list[NDArray[np.int64] | None] = []
    bag_counts: list[int] = []
    platt_params: list[tuple[float, float] | None] = []
    bag_splits_returned: list[int] = []

    orig_bag_folds = lgb_mod._person_stratified_bag_folds
    orig_fit = lgb_mod.fit_lightgbm

    def _spy_bag_folds(
        y: NDArray[np.bool_],
        pids: NDArray[np.int64] | None,
        n_folds: int,
        seed: int,
    ) -> list[tuple[NDArray[np.int64], NDArray[np.int64]]]:
        splits = orig_bag_folds(y, pids, n_folds, seed)
        bag_splits_returned.append(len(splits))
        return splits

    def _spy_fit(
        spec: pg.LightGBM,
        training: TrainingData,
        **kwargs: object,
    ) -> lgb_mod.LightGBMFitted:
        seen_person_ids.append(training.person_ids)
        fitted = orig_fit(spec, training, **kwargs)  # type: ignore[arg-type]
        bag_counts.append(fitted.n_bags)
        platt_params.append(fitted.platt_calibration)
        return fitted

    monkeypatch.setattr(lgb_mod, "_person_stratified_bag_folds", _spy_bag_folds)
    monkeypatch.setattr(lgb_mod, "fit_lightgbm", _spy_fit)

    est = pg.LightGBM(
        n_trees=5, num_leaves=7, learning_rate=0.1, min_child_samples=2, reg_lambda=1.0
    )
    assert est.bagging_folds == 5 and est.calibrate == "platt"
    found = cross_validate(
        candidates(est, pg.Tuning(), seed=0),
        [],
        features,
        outcome,
        days,
        persons,
        folds,
        scorer=log_likelihood,
        seed=11,
        threads=1,
    )
    assert len(seen_person_ids) == 2
    for k, pids in enumerate(seen_person_ids):
        fitting = np.setdiff1d(np.arange(features.n_rows, dtype=np.int64), folds[k])
        assert pids is not None
        np.testing.assert_array_equal(pids, persons[fitting])
    assert bag_splits_returned == [0, 0]
    assert bag_counts == [1, 1]
    assert platt_params == [None, None]
    assert bool(np.all(np.isfinite(found.risk)))
    assert bool(np.all((found.risk >= 0.0) & (found.risk <= 1.0)))
