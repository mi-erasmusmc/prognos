"""A general auditor of exports, and simulated data with small cells in every place.

The auditor does not look for known attacks. It collects every count an export shows
(from every CSV, from the Parquet files and ``development.json`` of the model
directories, and the coverage's means times the number of entries), expresses each as a
set of entries of the population (from the patient-level data the export was written
from), splits the population into the smallest groups those sets distinguish, and asks
an integer program whether some linear combination of the shown counts is the size of a
group of entries from 1 to ``min_cell_count - 1``. That covers every identity between
the counts: a ten-year band is its five-year groups, the sexes and the people of unknown
sex are everyone, the training and test sets are the population, and a covariate the
model does not use is still in its band.

What it covers: the population's counts in the attrition's last row, the evaluations'
sizes, the subgroup sizes, the covariate summaries (the CSV and the model directory's),
the coverage, ``development.json``, and the columns by outcome of each. The threshold
and calibration tables are checked by cumulative points within and across labels
(:func:`check_risk_tables`). The attrition's earlier rows and nested populations across
items are not covered here.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import prognos as pg
from prognos._analysis import Analysis, DevelopmentResult
from prognos._codec import spec_hash
from prognos._data import Attrition, AttritionStep, PredictionData
from prognos._diagnostics import diagnose_for_outcome
from prognos._evaluation import Evaluation, evaluate
from prognos._export import (
    _allowed_four_atoms,
    _horizon_totals,
    _suppressed_horizons,
    demographic_variable,
)
from prognos._provenance import capture_provenance
from prognos._split import Partition

PROBLEM = pg.Problem(target=pg.Cohort(1), outcome=pg.Cohort(3), time_at_risk=pg.TimeAtRisk(1, 365))
SURVIVAL_PROBLEM = pg.Problem(
    target=pg.Cohort(1),
    outcome=pg.Cohort(3),
    time_at_risk=pg.TimeAtRisk(1, 365),
    incomplete_follow_up="keep",
)
AGE_GROUPS = [(40, 44), (45, 49), (50, 54), (55, 59), (60, 64), (65, 69)]
SITE = pg.DataSource(
    name="site_b",
    cdm_source_name="Site B",
    cdm_version="v5.4",
    vocabulary_version=None,
    source_release_date=None,
    dialect="duckdb",
)


def _reference() -> pa.Table:
    names = ["sex = female", "sex = male", "covariate a", "covariate rare"]
    names += [f"age group: {lo}-{hi}" for lo, hi in AGE_GROUPS]
    k = len(names)
    return pa.table(
        {
            "covariate_id": pa.array(range(1, k + 1), pa.int64()),
            "name": names,
            "analysis": ["Demographics", "Demographics", "Concepts", "Concepts"]
            + ["Demographics"] * len(AGE_GROUPS),
            "concept_id": pa.array(range(100, 100 + k), pa.int64()),
            "window_start": pa.array(
                [None, None, -365, -365] + [None] * len(AGE_GROUPS), pa.int32()
            ),
            "window_end": pa.array([None, None, -1, -1] + [None] * len(AGE_GROUPS), pa.int32()),
            "is_binary": [True] * k,
            "missing_means_zero": [True] * k,
        }
    )


def small_cells_data(
    n: int,
    *,
    seed: int,
    outcomes: int | None = None,
    source: pg.DataSource | None = None,
    unknown_every: int | None = None,
) -> PredictionData:
    """``n`` entries with small cells everywhere.

    Three people of unknown sex; three aged 65-69 next to many aged 60-64; a covariate
    held by three people; a common covariate that raises the risk; ``outcomes`` entries
    with the outcome when given (else about a quarter). With ``unknown_every``, every
    entry at a multiple of it has unknown sex too (the large development of review
    finding S5: 62 of 6,000, with fewer than 20 outcomes).
    """
    rng = np.random.default_rng(seed)
    age = rng.integers(40, 65, n)
    age[:3] = [66, 67, 68]
    common = rng.random(n) < 0.3
    risk = 1 / (1 + np.exp(-(-1.6 + 1.3 * common + 0.03 * (age - 52))))
    outcome = rng.random(n) < risk
    if outcomes is not None:
        outcome[:] = False
        outcome[rng.choice(n, outcomes, replace=False)] = True
    sex = ["female" if i % 2 else "male" for i in range(n)]
    sex[5:8] = ["unknown"] * 3
    if unknown_every is not None:
        for i in range(0, n, unknown_every):
            sex[i] = "unknown"
    pairs = [(i, 1 if s == "female" else 2) for i, s in enumerate(sex) if s != "unknown"]
    pairs += [(i, 3) for i in range(n) if common[i]]
    pairs += [(i, 4) for i in (10, 11, 12)]
    for i, a in enumerate(age):
        for g, (lo, hi) in enumerate(AGE_GROUPS):
            if lo <= a <= hi:
                pairs.append((i, 5 + g))
    pairs.sort()
    population = pa.table(
        {
            "row_id": pa.array(range(n), pa.int32()),
            "person_id": pa.array(range(1, n + 1), pa.int64()),
            "index_date": pa.array([0] * n, pa.int32()).cast(pa.date32()),
            "outcome": pa.array(outcome.tolist(), pa.bool_()),
            "days_to_outcome": pa.array([100 if o else None for o in outcome], pa.int32()),
            "days_at_risk": pa.array([100] * n, pa.int32()),
            "follow_up_complete": pa.array([True] * n, pa.bool_()),
            "days_of_prior_observation": pa.array([400] * n, pa.int32()),
            "age": pa.array(age.tolist(), pa.int16()),
            "sex": pa.array(sex),
        }
    )
    covariates = pa.table(
        {
            "row_id": pa.array([r for r, _ in pairs], pa.int32()),
            "covariate_id": pa.array([c for _, c in pairs], pa.int64()),
            "value": pa.array([1.0] * len(pairs), pa.float32()),
        }
    )
    data = PredictionData.from_arrow(
        PROBLEM,
        population=population,
        covariates=covariates,
        covariate_reference=_reference(),
        source=source,
    )
    e = int(outcome.sum())
    steps = [
        AttritionStep(
            step="target_cohort",
            description="",
            entries=n + 13,
            persons=n + 13,
            outcomes=e + 6,
            removed_entries=0,
            removed_persons=0,
        ),
        AttritionStep(
            step="prior_outcome",
            description="",
            entries=n,
            persons=n,
            outcomes=e,
            removed_entries=13,
            removed_persons=13,
        ),
    ]
    return PredictionData._create(
        problem=data.problem,
        covariates=data.covariates,
        population=data.population,
        attrition=Attrition._create(steps),
        covariate_data=data.covariate_data,
        source=data.source,
        provenance=data.provenance,
    )


def small_cells_development(
    *,
    seed: int = 0,
    n: int = 800,
    n_test: int = 200,
    outcomes: int | None = None,
    unknown_every: int | None = None,
) -> DevelopmentResult:
    """A development on :func:`small_cells_data`, with three folds and ``n_test`` test rows."""
    import dataclasses

    data = small_cells_data(n, seed=seed, outcomes=outcomes, unknown_every=unknown_every)
    n_train = n - n_test
    parts = [f"fold_{i % 3}" for i in range(n_train)] + ["test"] * n_test
    order = np.random.default_rng(seed + 1).permutation(n)
    partition = Partition.from_arrow(
        pa.table(
            {
                "row_id": pa.array(order.tolist(), pa.int32()),
                "person_id": pa.array((order + 1).tolist(), pa.int64()),
                "part": parts,
            }
        )
    )
    estimator = pg.LogisticRegression(variance=1.0)
    model = pg.fit(estimator, data, partition)
    predictions = {
        "train": pg.predict(model, data, rows=partition.train, label="train"),
        "test": pg.predict(model, data, rows=partition.test, label="test"),
    }
    if model.cv_predictions is not None:
        predictions["cv"] = model.cv_predictions
    evaluations = {label: evaluate(p, bootstrap_samples=20) for label, p in predictions.items()}
    test = evaluations["test"]
    model = model._replace(
        development=dataclasses.replace(
            model.development,
            performance=test.metrics,
            test_n=test._counts()[0],
            test_n_outcomes=test._counts()[1],
        )
    )
    analysis = Analysis(problem=PROBLEM, estimator=estimator, name="dev")
    return DevelopmentResult._create(
        analysis=analysis,
        model=model,
        evaluation=evaluations,  # type: ignore[arg-type]
        diagnostics=pg.diagnose(data, partition),
        data=data,
        partition=partition,
        predictions=predictions,  # type: ignore[arg-type]
        provenance=capture_provenance(spec_hash=spec_hash(analysis), source=None, seed=0),
    )


def small_cells_validation(
    model: pg.Model,
    *,
    seed: int = 7,
    n: int = 400,
    outcomes: int | None = None,
    recalibrate: str | None = None,
    unknown_every: int | None = None,
) -> pg.ValidationResult:
    """A validation of ``model`` on :func:`small_cells_data`, recalibrated if asked."""
    import warnings

    from prognos._validation import _coverage, _hash

    data = small_cells_data(
        n, seed=seed, outcomes=outcomes, source=SITE, unknown_every=unknown_every
    )
    predictions = pg.predict(model, data, label="validation")
    result = pg.ValidationResult._create(
        model=model,
        problem=data.problem,
        evaluation=evaluate(predictions, bootstrap_samples=20),
        coverage=_coverage(model, data),
        diagnostics=pg.diagnose(data),
        attrition=data.attrition,
        source=data.source,
        same_source_as_development=False,
        predictions=predictions,
        data=data,
        recalibration=None,
        name="site b",
        provenance=capture_provenance(
            spec_hash=_hash("validate", model.provenance.spec_hash, spec_hash(data.problem)),
            source=data.source,
            seed=0,
        ),
    )
    if recalibrate is None:
        return result
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        recalibration = pg.recalibrate(result, method=recalibrate, folds=3)  # type: ignore[arg-type]
    return result._with_recalibration(recalibration)


def small_cells_survival_data(
    n: int,
    *,
    seed: int,
    outcomes: int | None = None,
    source: pg.DataSource | None = None,
    unknown_every: int | None = None,
    early_events: int | None = None,
    censored_count: int | None = None,
) -> PredictionData:
    """Survival counterpart of :func:`small_cells_data` with follow-up and censoring."""
    rng = np.random.default_rng(seed)
    age = rng.integers(40, 65, n)
    age[:3] = [66, 67, 68]
    common = rng.random(n) < 0.3
    risk = 1 / (1 + np.exp(-(-1.6 + 1.3 * common + 0.03 * (age - 52))))
    outcome = rng.random(n) < risk
    if outcomes is not None:
        outcome[:] = False
        outcome[rng.choice(n, outcomes, replace=False)] = True
    sex = ["female" if i % 2 else "male" for i in range(n)]
    sex[5:8] = ["unknown"] * 3
    if unknown_every is not None:
        for i in range(0, n, unknown_every):
            sex[i] = "unknown"
    pairs = [(i, 1 if s == "female" else 2) for i, s in enumerate(sex) if s != "unknown"]
    pairs += [(i, 3) for i in range(n) if common[i]]
    pairs += [(i, 4) for i in (10, 11, 12)]
    for i, a in enumerate(age):
        for g, (lo, hi) in enumerate(AGE_GROUPS):
            if lo <= a <= hi:
                pairs.append((i, 5 + g))
    pairs.sort()

    days_at_risk = np.full(n, 365, dtype=np.int32)
    follow_up_complete = np.ones(n, dtype=bool)
    days_to_outcome: list[int | None] = [None] * n
    outcome_idx = np.flatnonzero(outcome)
    if early_events is not None:
        rng.shuffle(outcome_idx)
        for idx in outcome_idx[:early_events]:
            day = int(rng.integers(15, 55))
            days_to_outcome[int(idx)] = day
            days_at_risk[int(idx)] = day
        for idx in outcome_idx[early_events:]:
            day = int(rng.integers(120, 355))
            days_to_outcome[int(idx)] = day
            days_at_risk[int(idx)] = day
    else:
        for idx in outcome_idx:
            day = int(rng.integers(20, 355))
            days_to_outcome[int(idx)] = day
            days_at_risk[int(idx)] = day
    non_outcome_idx = np.flatnonzero(~outcome)
    if censored_count is not None:
        chosen = rng.choice(
            non_outcome_idx, min(censored_count, non_outcome_idx.size), replace=False
        )
    else:
        chosen = non_outcome_idx[rng.random(non_outcome_idx.size) < 0.25]
    for idx in chosen:
        days_at_risk[int(idx)] = int(rng.integers(40, 350))
        follow_up_complete[int(idx)] = False

    population = pa.table(
        {
            "row_id": pa.array(range(n), pa.int32()),
            "person_id": pa.array(range(1, n + 1), pa.int64()),
            "index_date": pa.array([0] * n, pa.int32()).cast(pa.date32()),
            "outcome": pa.array(outcome.tolist(), pa.bool_()),
            "days_to_outcome": pa.array(days_to_outcome, pa.int32()),
            "days_at_risk": pa.array(days_at_risk.tolist(), pa.int32()),
            "follow_up_complete": pa.array(follow_up_complete.tolist(), pa.bool_()),
            "days_of_prior_observation": pa.array([400] * n, pa.int32()),
            "age": pa.array(age.tolist(), pa.int16()),
            "sex": pa.array(sex),
        }
    )
    covariates = pa.table(
        {
            "row_id": pa.array([r for r, _ in pairs], pa.int32()),
            "covariate_id": pa.array([c for _, c in pairs], pa.int64()),
            "value": pa.array([1.0] * len(pairs), pa.float32()),
        }
    )
    data = PredictionData.from_arrow(
        SURVIVAL_PROBLEM,
        population=population,
        covariates=covariates,
        covariate_reference=_reference(),
        source=source,
    )
    e = int(outcome.sum())
    steps = [
        AttritionStep(
            step="target_cohort",
            description="",
            entries=n + 13,
            persons=n + 13,
            outcomes=e + 6,
            removed_entries=0,
            removed_persons=0,
        ),
        AttritionStep(
            step="prior_outcome",
            description="",
            entries=n,
            persons=n,
            outcomes=e,
            removed_entries=13,
            removed_persons=13,
        ),
    ]
    return PredictionData._create(
        problem=data.problem,
        covariates=data.covariates,
        population=data.population,
        attrition=Attrition._create(steps),
        covariate_data=data.covariate_data,
        source=data.source,
        provenance=data.provenance,
    )


def small_cells_survival_development(
    *,
    seed: int = 0,
    n: int = 800,
    n_test: int = 200,
    horizons: Sequence[int] = (90, 180, 365),
    outcomes: int | None = None,
    early_events: int | None = None,
    censored_count: int | None = None,
) -> DevelopmentResult:
    """A survival development on :func:`small_cells_survival_data`."""
    import dataclasses

    data = small_cells_survival_data(
        n,
        seed=seed,
        outcomes=outcomes,
        early_events=early_events,
        censored_count=censored_count,
    )
    n_train = n - n_test
    parts = [f"fold_{i % 3}" for i in range(n_train)] + ["test"] * n_test
    order = np.random.default_rng(seed + 1).permutation(n)
    partition = Partition.from_arrow(
        pa.table(
            {
                "row_id": pa.array(order.tolist(), pa.int32()),
                "person_id": pa.array((order + 1).tolist(), pa.int64()),
                "part": parts,
            }
        )
    )
    estimator = pg.CoxRegression(variance=1.0)
    model = pg.fit(estimator, data, partition, horizons=list(horizons))
    predictions = {
        "train": pg.predict(model, data, rows=partition.train, label="train", horizons=horizons),
        "test": pg.predict(model, data, rows=partition.test, label="test", horizons=horizons),
    }
    if model.cv_predictions is not None:
        predictions["cv"] = model.cv_predictions
    evaluations = {label: evaluate(p, bootstrap_samples=20) for label, p in predictions.items()}
    test = evaluations["test"]
    model = model._replace(
        development=dataclasses.replace(
            model.development,
            performance=test.metrics,
            test_n=test._counts()[0],
            test_n_outcomes=test._counts()[1],
            _test_horizon_counts=_horizon_totals(test),
        )
    )
    analysis = Analysis(
        problem=SURVIVAL_PROBLEM, estimator=estimator, name="dev", horizons=horizons
    )
    return DevelopmentResult._create(
        analysis=analysis,
        model=model,
        evaluation=evaluations,  # type: ignore[arg-type]
        diagnostics=diagnose_for_outcome(data, partition, outcome_type="survival"),
        data=data,
        partition=partition,
        predictions=predictions,  # type: ignore[arg-type]
        provenance=capture_provenance(spec_hash=spec_hash(analysis), source=None, seed=0),
    )


def small_cells_survival_validation(
    model: pg.Model,
    *,
    seed: int = 7,
    n: int = 400,
    horizons: Sequence[int] = (90, 180, 365),
    outcomes: int | None = None,
    early_events: int | None = None,
    censored_count: int | None = None,
    recalibrate: str | None = None,
    recalibrate_horizon: int | None = None,
) -> pg.ValidationResult:
    """A validation of survival ``model`` on :func:`small_cells_survival_data`."""
    import warnings

    from prognos._validation import _coverage, _hash

    data = small_cells_survival_data(
        n,
        seed=seed,
        outcomes=outcomes,
        source=SITE,
        early_events=early_events,
        censored_count=censored_count,
    )
    predictions = pg.predict(model, data, label="validation", horizons=horizons)
    result = pg.ValidationResult._create(
        model=model,
        problem=data.problem,
        evaluation=evaluate(predictions, bootstrap_samples=20),
        coverage=_coverage(model, data),
        diagnostics=diagnose_for_outcome(data, outcome_type="survival"),
        attrition=data.attrition,
        source=data.source,
        same_source_as_development=False,
        predictions=predictions,
        data=data,
        recalibration=None,
        name="site b",
        provenance=capture_provenance(
            spec_hash=_hash("validate", model.provenance.spec_hash, spec_hash(data.problem)),
            source=data.source,
            seed=0,
        ),
    )
    if recalibrate is None:
        return result
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        recalibration = pg.recalibrate(
            result,
            method=recalibrate,  # type: ignore[arg-type]
            horizon=recalibrate_horizon,
            folds=3,
        )
    return result._with_recalibration(recalibration)


# --- The auditor ------------------------------------------------------------------------


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


Key = tuple[Any, ...]


@dataclass(frozen=True)
class Shown:
    """One count an export shows: where, its value, its family and the entries it counts.

    ``test`` tells, from an atom's key, whether the atom's entries are counted. Keys are
    what an attacker knows of the structure: in the demographic family (part, age,
    sex, outcome), where age is a five-year group (which lies in its ten-year band) or,
    for an entry without one, its band; in the family of another demographic variable
    (level, outcome); in the family of any other covariate (has it, outcome).
    """

    where: str
    value: int
    family: str
    test: Callable[[Key], bool]


@dataclass(frozen=True)
class Truth:
    """What the auditor knows of the population an export was written from."""

    outcome: np.ndarray
    part: np.ndarray  # "train", "test", "unused" or "all", one per entry
    age: np.ndarray
    sex: np.ndarray
    covariates: Mapping[int, np.ndarray]  # covariate id -> entries that have it
    names: Mapping[int, tuple[str, str]]  # covariate id -> (analysis, name)


def development_truth(result: DevelopmentResult) -> Truth:
    assert result._data is not None and result._partition is not None
    data = result._data
    part = np.full(data.population.num_rows, "unused", dtype=object)
    row_ids = data.population.column("row_id").to_numpy()
    position = {int(r): i for i, r in enumerate(row_ids)}
    for row_id in result._partition.train:
        part[position[int(row_id)]] = "train"
    for row_id in result._partition.test:
        part[position[int(row_id)]] = "test"
    return _truth(data, part)


def validation_truth(result: pg.ValidationResult) -> Truth:
    assert result._data is not None
    data = result._data
    return _truth(data, np.full(data.population.num_rows, "all", dtype=object))


def _truth(data: PredictionData, part: np.ndarray) -> Truth:
    population = data.population
    row_ids = population.column("row_id").to_numpy()
    position = {int(r): i for i, r in enumerate(row_ids)}
    long = data.covariate_data.to_arrow()
    covariates: dict[int, np.ndarray] = {}
    for row_id, covariate_id in zip(
        long.column("row_id").to_pylist(), long.column("covariate_id").to_pylist(), strict=True
    ):
        members = covariates.setdefault(int(covariate_id), np.zeros(len(row_ids), dtype=bool))
        members[position[int(row_id)]] = True
    reference = data.covariate_data.reference
    names = {
        int(i): (str(a), str(n))
        for i, a, n in zip(
            reference.column("covariate_id").to_pylist(),
            reference.column("analysis").to_pylist(),
            reference.column("name").to_pylist(),
            strict=True,
        )
    }
    age = population.column("age").to_numpy(zero_copy_only=False).astype(float)
    return Truth(
        outcome=population.column("outcome").to_numpy(zero_copy_only=False).astype(bool),
        part=part,
        age=age,
        sex=np.array([s or "none" for s in population.column("sex").to_pylist()], dtype=object),
        covariates=covariates,
        names=names,
    )


def _variable(truth: Truth, covariate_id: int) -> str | None:
    analysis, name = truth.names.get(covariate_id, ("", ""))
    return demographic_variable(analysis, name)


def _keys(truth: Truth) -> dict[str, list[Key]]:
    """The key of every entry in each family."""
    n = len(truth.outcome)
    age_key: list[str] = []
    for i in range(n):
        band = "none" if not np.isfinite(truth.age[i]) else f"band:{int(truth.age[i] // 10 * 10)}"
        age_key.append(band)
    levels: dict[str, list[str]] = {}
    for covariate_id, members in truth.covariates.items():
        variable = _variable(truth, covariate_id)
        if variable is None:
            continue
        name = truth.names[covariate_id][1]
        column = levels.setdefault(variable, ["none"] * n)
        for i in np.flatnonzero(members):
            column[i] = name
    if "age group" in levels:
        age_key = [
            g if g != "none" else b for g, b in zip(levels["age group"], age_key, strict=True)
        ]
    outcome = truth.outcome.tolist()
    keys: dict[str, list[Key]] = {
        "demographic": list(
            zip(truth.part.tolist(), age_key, truth.sex.tolist(), outcome, strict=True)
        )
    }
    for variable, column in levels.items():
        if variable not in ("age group", "sex"):
            keys[f"variable:{variable}"] = list(zip(column, outcome, strict=True))
    for covariate_id, members in truth.covariates.items():
        if _variable(truth, covariate_id) is None:
            keys[f"covariate:{covariate_id}"] = list(zip(members.tolist(), outcome, strict=True))
    return keys


def _band(age_key: str) -> int | None:
    if age_key.startswith("band:"):
        return int(age_key[5:])
    if age_key.startswith("age group:"):
        return int(age_key.split(":")[1].strip().split("-")[0]) // 10 * 10
    return None


def _int(text: object) -> int | None:
    if text in ("", None):
        return None
    return int(float(str(text)))


def collect_counts(directory: Path, truth: Truth, *, kind: str) -> list[Shown]:
    """Every count of the population an export item shows, with what it counts."""
    shown: list[Shown] = []

    def add(where: str, value: object, family: str, test: Callable[[Key], bool]) -> None:
        number = _int(value)
        if number is not None:
            shown.append(Shown(where, number, family, test))

    def demographic(where: str, n: object, e: object, test: Callable[[Key], bool]) -> None:
        add(f"{where}:n", n, "demographic", test)
        add(f"{where}:outcomes", e, "demographic", lambda k: test(k) and bool(k[3]))

    attrition = _read(directory / "attrition.csv")
    demographic(
        "attrition:last", attrition[-1]["entries"], attrition[-1]["outcomes"], lambda k: True
    )
    label_part = {"train": "train", "cv": "train", "test": "test"}

    def part_of(label: str) -> Callable[[Key], bool]:
        if kind == "validation":
            return lambda k: True
        return lambda k: k[0] == label_part[label]

    for row in _read(directory / "evaluation.csv"):
        demographic(
            f"evaluation:{row['label']}", row["n"], row["n_outcomes"], part_of(row["label"])
        )
    for row in _read(directory / "subgroup.csv"):
        in_part = part_of(row["label"])
        variable, value = row["subgroup"].split("=", 1)
        if variable == "age_group":
            low = int(value.split("-")[0])

            def test(k: Key, low: int = low, in_part: Callable[[Key], bool] = in_part) -> bool:
                return in_part(k) and _band(k[1]) == low

        elif variable == "sex":

            def test(k: Key, value: str = value, in_part: Callable[[Key], bool] = in_part) -> bool:
                return in_part(k) and k[2] == value

        else:
            continue
        demographic(f"subgroup:{row['label']}:{row['subgroup']}", row["n"], row["n_outcomes"], test)
    summaries: list[tuple[str, list[dict[str, Any]]]] = []
    if (directory / "covariate_summary.csv").is_file():
        summaries.append(("covariate_summary.csv", _read(directory / "covariate_summary.csv")))
    if kind == "development":
        model = pq.read_table(directory / "model" / "covariate_summary.parquet").to_pylist()
        summaries.append(("model/covariate_summary.parquet", model))
        document = json.loads((directory / "model" / "development.json").read_text())
        demographic("development.json", document["n"], document["n_outcomes"], lambda k: True)
        demographic(
            "development.json:test",
            document.get("test_n"),
            document.get("test_n_outcomes"),
            lambda k: k[0] == "test",
        )
    if kind == "validation":
        n = len(truth.outcome)
        rows = []
        for row in _read(directory / "coverage.csv"):
            if row["validation_mean"] == "":
                continue
            count = float(row["validation_mean"]) * n
            if abs(count - round(count)) < 1e-6:
                rows.append(
                    {**row, "count": round(count), "count_outcome": None, "count_no_outcome": None}
                )
        summaries.append(("coverage.csv", rows))
    for source, rows in summaries:
        for row in rows:
            covariate_id = int(row["covariate_id"])
            variable = _variable(truth, covariate_id)
            name = truth.names.get(covariate_id, ("", row["name"]))[1]
            where = f"{source}:{name}"
            if variable in ("age group", "sex"):
                index, level = (
                    (1, name) if variable == "age group" else (2, name.split("=", 1)[1].strip())
                )

                def has(k: Key, index: int = index, level: str = level) -> bool:
                    return bool(k[index] == level)

                family = "demographic"
                outcome_at = 3
            elif variable is not None:

                def has(k: Key, level: str = name) -> bool:
                    return bool(k[0] == level)

                family, outcome_at = f"variable:{variable}", 1
            else:

                def has(k: Key) -> bool:
                    return bool(k[0])

                family, outcome_at = f"covariate:{covariate_id}", 1
            add(f"{where}:count", row["count"], family, has)
            add(
                f"{where}:count_outcome",
                row["count_outcome"],
                family,
                lambda k, has=has, at=outcome_at: has(k) and bool(k[at]),
            )
            add(
                f"{where}:count_no_outcome",
                row["count_no_outcome"],
                family,
                lambda k, has=has, at=outcome_at: has(k) and not k[at],
            )
    # Every family knows the population's totals.
    totals = [s for s in shown if s.where in ("attrition:last:n", "attrition:last:outcomes")]
    families = {s.family for s in shown} - {"demographic"}
    for family in families:
        at = 1
        for total in totals:
            if total.where.endswith(":n"):
                shown.append(Shown(total.where, total.value, family, lambda k: True))
            else:
                shown.append(Shown(total.where, total.value, family, lambda k, at=at: bool(k[at])))
    return shown


def find_small_group(shown: Sequence[Shown], truth: Truth, minimum: int) -> str | None:
    """Return how a group of 1 to ``minimum - 1`` entries follows from the shown counts.

    In each family the entries are split into atoms: every combination of the levels of
    its key, including combinations no entry has (an attacker does not know which are
    empty). A group is a union of atoms; it follows from the shown counts when its
    indicator is a linear combination of theirs (coefficients from -20 to 20). An
    integer program searches each family for one whose size is from 1 to
    ``minimum - 1``. Returns ``None`` when there is none.
    """
    import itertools

    from scipy.optimize import Bounds, LinearConstraint, milp

    if minimum <= 1 or not shown:
        return None
    keys = _keys(truth)
    for family in sorted({s.family for s in shown}):
        entries = keys[family]
        counts = [s for s in shown if s.family == family]
        components = [sorted({k[i] for k in entries}, key=str) for i in range(len(entries[0]))]
        atoms = list(itertools.product(*components))
        index = {atom: j for j, atom in enumerate(atoms)}
        sizes = np.zeros(len(atoms))
        for key in entries:
            sizes[index[key]] += 1
        incidence = np.array([[s.test(atom) for atom in atoms] for s in counts], dtype=float)
        for s, row in zip(counts, incidence, strict=True):
            true = int(row @ sizes)
            assert true == s.value, f"the auditor reads {s.where} wrongly: {s.value} != {true}"
        k, m = incidence.shape
        equality = LinearConstraint(np.hstack([incidence.T, -np.eye(m)]), 0, 0)
        size = LinearConstraint(np.concatenate([np.zeros(k), sizes])[None, :], 1, minimum - 1)
        bounds = Bounds(
            np.concatenate([np.full(k, -20.0), np.zeros(m)]),
            np.concatenate([np.full(k, 20.0), np.ones(m)]),
        )
        integrality = np.concatenate([np.zeros(k), np.ones(m)])
        found = milp(
            np.zeros(k + m), constraints=[equality, size], bounds=bounds, integrality=integrality
        )
        if found.status != 0 or found.x is None:
            continue
        chosen = np.round(found.x[k:]).astype(bool)
        weights = found.x[:k]
        group = int(sizes[chosen].sum())
        if not np.allclose(incidence.T @ weights, chosen, atol=1e-6) or not 0 < group < minimum:
            continue
        terms = [
            f"{w:+.3g} x {counts[i].where} ({counts[i].value})"
            for i, w in enumerate(weights)
            if abs(w) > 1e-7
        ]
        members = [atoms[j] for j in np.flatnonzero(chosen) if sizes[j]]
        return f"a group of {group} entries {members} = " + " ".join(terms)
    return None


def audit_counts(directory: Path, truth: Truth, minimum: int, *, kind: str) -> None:
    """Assert that no count of 1 to ``minimum - 1`` follows from one export item."""
    shown = collect_counts(directory, truth, kind=kind)
    leak = find_small_group(shown, truth, minimum)
    assert leak is None, f"{directory}: {leak}"


# --- Thresholds and calibration ---------------------------------------------------------


def _cumulative_points(directory: Path, label: str) -> list[tuple[str, int, int]]:
    """Known (outcomes, others) flagged at some cutoff: threshold rows, groups, all, none."""
    points: list[tuple[str, int, int]] = [("nobody", 0, 0)]
    for row in _read(directory / "threshold.csv"):
        if row["label"] != label or row["horizon"] != "" or row["true_positives"] == "":
            continue
        tp, fp = int(row["true_positives"]), int(row["false_positives"])
        points.append((f"{label} threshold {row['threshold']}", tp, fp))
        points.append(
            ("everyone", tp + int(row["false_negatives"]), fp + int(row["true_negatives"]))
        )
    groups = [
        r
        for r in _read(directory / "calibration.csv")
        if r["label"] == label and r["horizon"] == ""
    ]
    groups.sort(key=lambda r: int(r["risk_group"]))
    if groups and all(g["n"] != "" for g in groups):
        for k in range(len(groups)):
            above = groups[k:]
            e = sum(int(g["n_outcomes"]) for g in above)
            o = sum(int(g["n"]) for g in above) - e
            points.append((f"{label} group {groups[k]['risk_group']}+", e, o))
    return list(dict.fromkeys(points))


def check_risk_tables(directory: Path, minimum: int, labels: Sequence[str]) -> None:
    """No two cumulative counts of one label, or of two labels of the same entries, differ
    by 1 to ``minimum - 1`` outcomes or others in the same direction."""
    if minimum <= 1:
        return
    points = [p for label in labels for p in _cumulative_points(directory, label)]
    for i, (a, ea, oa) in enumerate(points):
        for b, eb, ob in points[i + 1 :]:
            de, do = ea - eb, oa - ob
            if de * do < 0:
                continue
            small = any(0 < abs(v) < minimum for v in (de, do))
            assert not small, f"{directory}: {a} minus {b} gives ({de}, {do})"


def _cell_allowed(value: int | None, minimum: int) -> bool:
    return value is None or value == 0 or abs(value) >= minimum


def _raw_horizon_groups(
    evaluation: Evaluation,
) -> dict[int, dict[int, tuple[int, int, int, int]]]:
    by_h: dict[int, dict[int, tuple[int, int, int, int]]] = {}
    for r in evaluation.calibration.to_pylist():
        if r.get("horizon") is None or r.get("n") is None:
            continue
        h = int(r["horizon"])
        rg = int(r["risk_group"])
        n = int(r["n"])
        e = int(r["n_outcomes"])
        c = int(r["n_censored"])
        by_h.setdefault(h, {})[rg] = (n, e, c, n - e - c)
    return by_h


def check_survival_tables(
    directory: Path,
    minimum: int,
    labels: Sequence[str],
    *,
    evaluations: Mapping[str, Evaluation] | None = None,
) -> None:
    """Audit survival calibration, threshold, and metric CSVs across horizons and subgroups."""
    if minimum <= 1:
        return
    eval_totals = {
        r["label"]: (_int(r["n"]), _int(r["n_outcomes"]))
        for r in _read(directory / "evaluation.csv")
    }
    cal_by_label_h: dict[tuple[str, int], list[dict[str, str]]] = {}
    for row in _read(directory / "calibration.csv"):
        if row["label"] in labels and row["horizon"] != "":
            cal_by_label_h.setdefault((row["label"], int(row["horizon"])), []).append(row)

    # 1. Calibration table: 7 compartments, evaluation complements, hidden sums, cross-horizon
    # differences.
    shown_cal: dict[tuple[str, int], dict[int, tuple[int, int, int, int]]] = {}
    all_shown_cal: set[tuple[str, int]] = set()
    for (label, h), rows in cal_by_label_h.items():
        rows.sort(key=lambda r: int(r["risk_group"]))
        shown_map: dict[int, tuple[int, int, int, int]] = {}
        for r in rows:
            if r["n"] == "":
                continue
            n_g, e_g, c_g = int(r["n"]), int(r["n_outcomes"]), int(r["n_censored"])
            u_g = n_g - e_g - c_g
            for v in (n_g, e_g, c_g, u_g, n_g - e_g, n_g - c_g, e_g + c_g):
                assert _cell_allowed(v, minimum), (directory, label, h, r, v)
            shown_map[int(r["risk_group"])] = (n_g, e_g, c_g, u_g)
        shown_cal[(label, h)] = shown_map
        if len(shown_map) == len(rows) and rows:
            all_shown_cal.add((label, h))
        n_tot, e_tot = eval_totals.get(label, (None, None))
        if shown_map and n_tot is not None and e_tot is not None:
            rest_n = n_tot - sum(v[0] for v in shown_map.values())
            rest_e = e_tot - sum(v[1] for v in shown_map.values())
            assert _cell_allowed(rest_n, minimum) and _cell_allowed(rest_e, minimum), (
                label,
                h,
                rest_n,
                rest_e,
            )
        if evaluations is not None and label in evaluations:
            raw_h = _raw_horizon_groups(evaluations[label]).get(h, {})
            hidden_ids = {int(r["risk_group"]) for r in rows if r["n"] == ""}
            if hidden_ids and shown_map and all(rg in raw_h for rg in hidden_ids):
                hn = sum(raw_h[rg][0] for rg in hidden_ids)
                he = sum(raw_h[rg][1] for rg in hidden_ids)
                hc = sum(raw_h[rg][2] for rg in hidden_ids)
                hu = hn - he - hc
                for v in (hn, he, hc, hu, hn - he, hn - hc, he + hc):
                    assert _cell_allowed(v, minimum), (directory, label, h, hidden_ids, v)

    for label in labels:
        hs = sorted(h for lbl, h in cal_by_label_h if lbl == label)
        raw_by_h = (
            _raw_horizon_groups(evaluations[label])
            if (evaluations and label in evaluations)
            else {}
        )
        for i, h1 in enumerate(hs):
            m1 = shown_cal[(label, h1)]
            for h2 in hs[i + 1 :]:
                m2 = shown_cal[(label, h2)]
                for rg in set(m1) & set(m2):
                    n1, e1, c1, u1 = m1[rg]
                    n2, e2, c2, u2 = m2[rg]
                    for diff in (n2 - n1, e2 - e1, c2 - c1, u1 - u2):
                        assert _cell_allowed(diff, minimum), (label, h1, h2, rg, diff)
                if (label, h1) in all_shown_cal and (label, h2) in all_shown_cal:
                    tot1 = [sum(v[k] for v in m1.values()) for k in range(4)]
                    tot2 = [sum(v[k] for v in m2.values()) for k in range(4)]
                    for diff in (tot2[1] - tot1[1], tot2[2] - tot1[2], tot1[3] - tot2[3]):
                        assert _cell_allowed(diff, minimum), (label, h1, h2, diff)
                if raw_by_h and m1 and m2:
                    all_rgs = {int(r["risk_group"]) for r in cal_by_label_h[(label, h1)]}
                    hidden_1 = {
                        int(r["risk_group"]) for r in cal_by_label_h[(label, h1)] if r["n"] == ""
                    }
                    hidden_2 = {
                        int(r["risk_group"]) for r in cal_by_label_h[(label, h2)] if r["n"] == ""
                    }
                    raw1, raw2 = raw_by_h.get(h1, {}), raw_by_h.get(h2, {})
                    to_check: list[set[int]] = []
                    if hidden_1 and hidden_1.isdisjoint(hidden_2):
                        to_check.append(hidden_1)
                    if hidden_2 and hidden_2.isdisjoint(hidden_1):
                        to_check.append(hidden_2)
                    union_h = hidden_1 | hidden_2
                    if union_h and len(union_h) < len(all_rgs):
                        to_check.append(union_h)
                    for subset in to_check:
                        if all(rg in raw1 and rg in raw2 for rg in subset):
                            diffs = [
                                sum(raw2[rg][k] - raw1[rg][k] for rg in subset) for k in range(4)
                            ]
                            for diff in (diffs[0], diffs[1], diffs[2], -diffs[3]):
                                assert _cell_allowed(diff, minimum), (label, h1, h2, subset, diff)

    # 2. Threshold table: within-horizon, cross-horizon, zero-censoring calibration cutoffs.
    thr_by_label_h: dict[tuple[str, int], dict[float, tuple[int, int, int, int]]] = {}
    everyone_by_label_h: dict[tuple[str, int], tuple[int, int]] = {}
    for row in _read(directory / "threshold.csv"):
        if row["label"] not in labels or row["horizon"] == "" or row["true_positives"] == "":
            continue
        key = (row["label"], int(row["horizon"]))
        tp, fp = int(row["true_positives"]), int(row["false_positives"])
        tn, fn = int(row["true_negatives"]), int(row["false_negatives"])
        thr_by_label_h.setdefault(key, {})[float(row["threshold"])] = (tp, fp, tn, fn)
        everyone_by_label_h[key] = (tp + fn, fp + tn)

    for (label, h), shown_t in thr_by_label_h.items():
        ev_h, ctrl_h = everyone_by_label_h[(label, h)]
        assert _cell_allowed(ev_h, minimum) and _cell_allowed(ctrl_h, minimum)
        ordered_pts = [shown_t[t] for t in sorted(shown_t)]
        for k in range(4):
            vals = [p[k] for p in ordered_pts]
            for a_idx in range(len(vals)):
                for b_idx in range(a_idx + 1, len(vals)):
                    assert _cell_allowed(vals[a_idx] - vals[b_idx], minimum), (label, h, k)
        for tp, fp, tn, fn in ordered_pts:
            for v in (tp, fp, tn, fn, ev_h - tp, ctrl_h - fp):
                assert _cell_allowed(v, minimum), (label, h, v)
        cal_rows_h = sorted(cal_by_label_h.get((label, h), []), key=lambda r: int(r["risk_group"]))
        if cal_rows_h:
            if evaluations and label in evaluations:
                raw_h_map = _raw_horizon_groups(evaluations[label]).get(h, {})
                zero_cens = bool(raw_h_map) and sum(v[2] for v in raw_h_map.values()) == 0
            else:
                zero_cens = (label, h) in all_shown_cal and all(
                    int(r["n_censored"]) == 0 for r in cal_rows_h
                )
            if zero_cens:
                cal_pts: list[tuple[int, int]] = []
                ae, ao = 0, 0
                for cr in reversed(cal_rows_h):
                    if cr["n"] == "" or cr["min_risk"] == "":
                        break
                    ae += int(cr["n_outcomes"])
                    ao += int(cr["n"]) - int(cr["n_outcomes"])
                    cal_pts.append((ae, ao))
                pe, po = 0, 0
                for idx_r in range(len(cal_rows_h) - 1):
                    cr = cal_rows_h[idx_r]
                    if cr["n"] == "":
                        break
                    pe += int(cr["n_outcomes"])
                    po += int(cr["n"]) - int(cr["n_outcomes"])
                    nxt = cal_rows_h[idx_r + 1]
                    if nxt["min_risk"] != "" or cr["max_risk"] != "":
                        cal_pts.append((ev_h - pe, ctrl_h - po))
                for tp, fp, _, _ in ordered_pts:
                    for ce, co in cal_pts:
                        assert _cell_allowed(tp - ce, minimum) and _cell_allowed(fp - co, minimum)

    for label in labels:
        hs = sorted(h for lbl, h in thr_by_label_h if lbl == label)
        for i, h1 in enumerate(hs):
            t1, (ev1, ctrl1) = thr_by_label_h[(label, h1)], everyone_by_label_h[(label, h1)]
            for h2 in hs[i + 1 :]:
                t2, (ev2, ctrl2) = thr_by_label_h[(label, h2)], everyone_by_label_h[(label, h2)]
                assert _cell_allowed(ev2 - ev1, minimum) and _cell_allowed(ctrl1 - ctrl2, minimum)
                for thr1, (tp1, fp1, tn1, fn1) in t1.items():
                    for thr2, (tp2, fp2, tn2, fn2) in t2.items():
                        assert _cell_allowed((tp2 + fp2) - (tp1 + fp1), minimum), (
                            label,
                            h1,
                            thr1,
                            h2,
                            thr2,
                        )
                        de, do = tp2 - tp1, fp2 - fp1
                        dtn, dfn = tn1 - tn2, fn1 - fn2
                        if thr1 == thr2:
                            for diff in (de, do, dtn, dfn):
                                assert _cell_allowed(diff, minimum), (label, h1, h2, thr1, diff)
                        else:
                            if de * do >= 0:
                                assert _cell_allowed(de, minimum) and _cell_allowed(do, minimum), (
                                    label,
                                    h1,
                                    thr1,
                                    h2,
                                    thr2,
                                    de,
                                    do,
                                )
                            if dtn * dfn >= 0:
                                assert _cell_allowed(dtn, minimum) and _cell_allowed(
                                    dfn, minimum
                                ), (label, h1, h2, thr1, thr2, dtn, dfn)

    # 3. Metric table & model/development.json: overall 4-atom & cross-horizon complements.
    if evaluations is None:
        return
    metric_rows = _read(directory / "metric.csv")
    for label in labels:
        ev = evaluations.get(label)
        if ev is None or ev.outcome_type != "survival":
            continue
        raw_by_h = _raw_horizon_groups(ev)
        if not raw_by_h:
            continue
        last_h = max(raw_by_h)
        _, e_total = ev._counts()
        totals_h = {
            h: (
                sum(v[0] for v in g.values()),
                sum(v[1] for v in g.values()),
                sum(v[2] for v in g.values()),
            )
            for h, g in raw_by_h.items()
        }
        overall_hs = sorted(
            {
                last_h if r["horizon"] == "" else int(r["horizon"])
                for r in metric_rows
                if r["label"] == label and r["subgroup"] == "" and r["value"] != ""
            }
        )
        for h in overall_hs:
            n_h, e_h, c_h = totals_h[h]
            if e_total is not None:
                assert _allowed_four_atoms(n_h, e_h, c_h, e_total, minimum), (label, h)
        for i, h1 in enumerate(overall_hs):
            _, e1, c1 = totals_h[h1]
            u1 = totals_h[h1][0] - e1 - c1
            for h2 in overall_hs[i + 1 :]:
                _, e2, c2 = totals_h[h2]
                u2 = totals_h[h2][0] - e2 - c2
                for diff in (e2 - e1, c2 - c1, u1 - u2):
                    assert _cell_allowed(diff, minimum), (label, h1, h2, diff)
        sub_h_counts = ev._subgroup_horizon_counts
        if sub_h_counts is None:
            continue
        sub_tot = {
            str(r["subgroup"]): (int(r["n"]), int(r["n_outcomes"]))
            for r in ev.subgroups.to_pylist()
            if r["n"] is not None and r["n_outcomes"] is not None
        }
        shown_sub_h: set[tuple[str, int]] = set()
        for r in metric_rows:
            if r["label"] == label and r["subgroup"] != "" and r["value"] != "":
                h = last_h if r["horizon"] == "" else int(r["horizon"])
                shown_sub_h.add((r["subgroup"], h))
        for s, h in shown_sub_h:
            n_s, e_s, c_s = sub_h_counts[(s, h)]
            _, e_s_tot = sub_tot[s]
            assert _allowed_four_atoms(n_s, e_s, c_s, e_s_tot, minimum), (label, s, h)
        by_sub: dict[str, list[int]] = {}
        by_h_var: dict[tuple[int, str], list[str]] = {}
        for s, h in shown_sub_h:
            by_sub.setdefault(s, []).append(h)
            by_h_var.setdefault((h, s.split("=")[0]), []).append(s)
        for s, shs in by_sub.items():
            shs.sort()
            for i, h1 in enumerate(shs):
                n1, e1, c1 = sub_h_counts[(s, h1)]
                u1 = n1 - e1 - c1
                for h2 in shs[i + 1 :]:
                    n2, e2, c2 = sub_h_counts[(s, h2)]
                    u2 = n2 - e2 - c2
                    for diff in (e2 - e1, c2 - c1, u1 - u2):
                        assert _cell_allowed(diff, minimum), (label, s, h1, h2, diff)
        for (h, var), active in by_h_var.items():
            n_h, e_h, c_h = totals_h[h]
            sn = sum(sub_h_counts[(s, h)][0] for s in active)
            se = sum(sub_h_counts[(s, h)][1] for s in active)
            sc = sum(sub_h_counts[(s, h)][2] for s in active)
            if e_total is not None:
                rem_e_tot = e_total - sum(sub_tot[s][1] for s in active)
                assert _allowed_four_atoms(n_h - sn, e_h - se, c_h - sc, rem_e_tot, minimum), (
                    label,
                    h,
                    var,
                )
        all_vars = {var for _, var in by_h_var}
        for var in all_vars:
            for i, h1 in enumerate(overall_hs):
                act1 = set(by_h_var.get((h1, var), ()))
                for h2 in overall_hs[i + 1 :]:
                    common = sorted(act1 & set(by_h_var.get((h2, var), ())))
                    if not common:
                        continue
                    rn1 = totals_h[h1][0] - sum(sub_h_counts[(s, h1)][0] for s in common)
                    re1 = totals_h[h1][1] - sum(sub_h_counts[(s, h1)][1] for s in common)
                    rc1 = totals_h[h1][2] - sum(sub_h_counts[(s, h1)][2] for s in common)
                    ru1 = rn1 - re1 - rc1
                    rn2 = totals_h[h2][0] - sum(sub_h_counts[(s, h2)][0] for s in common)
                    re2 = totals_h[h2][1] - sum(sub_h_counts[(s, h2)][1] for s in common)
                    rc2 = totals_h[h2][2] - sum(sub_h_counts[(s, h2)][2] for s in common)
                    ru2 = rn2 - re2 - rc2
                    if rn1 == 0 and rn2 == 0:
                        continue
                    for diff in (re2 - re1, rc2 - rc1, ru1 - ru2):
                        assert _cell_allowed(diff, minimum), (label, var, h1, h2, common, diff)

    dev_json = directory / "model" / "development.json"
    if (
        dev_json.is_file()
        and "test" in evaluations
        and evaluations["test"].outcome_type == "survival"
    ):
        payload = json.loads(dev_json.read_text())
        perf = payload.get("performance")
        if perf is not None:
            sup_test = _suppressed_horizons(evaluations["test"], minimum)
            last_test = evaluations["test"]._last_horizon()
            for row in perf:
                if row.get("value") is None:
                    continue
                row_h = row.get("horizon")
                if row_h is None:
                    assert last_test is None or last_test not in sup_test, (dev_json, row)
                else:
                    assert int(row_h) not in sup_test, (dev_json, row)
