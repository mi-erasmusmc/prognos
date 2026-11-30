# Extending prognos

Every extension point lives in `prognos.extend`. Subclass the base class for what you want to add;
in-memory extensions need no registration, while extensions that travel inside a saved `Study`,
`Model`, or `Analysis` are decorated with `@register("package.Name")` above `@dataclass`.

## Extension points at a glance

| Base class(es) | Purpose | Key methods |
|---|---|---|
| `Metric` | Custom binary or survival metric | `compute(risk, outcome, days_at_risk, *, horizon=None)` |
| `PreprocessingStep` + `FittedStep` | Fold-safe feature transform | `fit`, `transform`, `state`, `load_fitted` |
| `CovariateAnalysis` | Custom OMOP SQL covariate | `build_sql(ExtractionContext)` |
| `Estimator` + `FittedEstimator` | Custom prediction algorithm | `fit`, `predict_risk`, `save`, `load_fitted` *(optional: `importance`, `fit_prepared`, `linear_weights`)* |

## Writing an extension

=== "Metric"

    Pass custom metrics via `extra_metrics=[TopDecileLift()]` to `pg.develop`, `pg.evaluate`, or `pg.Analysis`:

    ```python
    from typing import ClassVar

    import numpy as np
    from numpy.typing import NDArray

    from prognos.extend import Metric, OutcomeType, register


    @register("mylab.TopDecileLift")
    class TopDecileLift(Metric):
        """Positive outcome rate in the top predicted risk decile divided by overall prevalence."""

        name: ClassVar[str] = "top_decile_lift"
        outcome_type: ClassVar[OutcomeType] = "binary"

        def compute(
            self,
            risk: NDArray[np.float64],
            outcome: NDArray[np.bool_],
            days_at_risk: NDArray[np.int64],
            *,
            horizon: int | None = None,
        ) -> float:
            top = risk >= np.quantile(risk, 0.9)
            return float(outcome[top].mean() / outcome.mean())
    ```

=== "PreprocessingStep"

    Pass custom steps inside `preprocessing=[..., Clip(quantile=0.99)]`. Always return
    `features.with_matrix(matrix)` so dated events and covariate metadata stay intact:

    ```python
    from collections.abc import Mapping
    from dataclasses import dataclass
    from typing import Any

    import numpy as np

    from prognos.extend import Features, FittedStep, PreprocessingStep, TrainingData, register


    class FittedClip(FittedStep):
        """Fitted clipping step holding the upper training quantile."""

        def __init__(self, upper: float) -> None:
            self.upper = upper

        def transform(self, features: Features) -> Features:
            matrix = features.to_csr().copy()
            matrix.data = np.minimum(matrix.data, self.upper)
            return features.with_matrix(matrix)

        def state(self) -> Mapping[str, Any]:
            return {"upper": self.upper}


    @register("mylab.Clip")
    @dataclass(frozen=True, slots=True, kw_only=True)
    class Clip(PreprocessingStep):
        """Clip non-zero covariate values at a training quantile."""

        quantile: float = 0.99

        def fit(self, training: TrainingData) -> FittedStep:
            values = training.features.to_csr().data
            return FittedClip(float(np.quantile(values, self.quantile)) if values.size else 0.0)

        def load_fitted(self, state: Mapping[str, Any]) -> FittedStep:
            return FittedClip(float(state["upper"]))
    ```

=== "CovariateAnalysis"

    Add custom OMOP SQL analyses via `pg.Covariates.default().add(EmergencyVisits())`:

    ```python
    from dataclasses import dataclass
    from typing import ClassVar

    from prognos.covariates import Window
    from prognos.extend import CovariateAnalysis, ExtractionContext, register


    @register("mylab.EmergencyVisits")
    @dataclass(frozen=True, slots=True, kw_only=True)
    class EmergencyVisits(CovariateAnalysis):
        """Count emergency department visits in the prior year."""

        is_binary: ClassVar[bool] = False
        window: Window = Window(-365, -1)

        def build_sql(self, context: ExtractionContext) -> str:
            return f"""
                SELECT c.row_id, 9203 AS covariate_key, 'Emergency visits' AS covariate_name,
                       {context.cast_float("COUNT(*)")} AS value
                FROM {context.cohort_table} c
                JOIN {context.cdm_table("visit_occurrence")} v ON v.person_id = c.person_id
                WHERE v.visit_concept_id = 9203
                  AND {context.in_window("v.visit_start_date", self.window)}
                GROUP BY c.row_id
            """
    ```

=== "Estimator"

    Pass custom estimators via `pg.develop(problem, cdm, estimator=PrevalenceModel(smoothing=2.0))`:

    ```python
    import json
    import os
    from collections.abc import Sequence
    from dataclasses import dataclass
    from pathlib import Path
    from typing import ClassVar

    import numpy as np
    from numpy.typing import NDArray

    from prognos.extend import Estimator, Features, FittedEstimator, OutcomeType, TrainingData, register


    class FittedPrevalenceModel(FittedEstimator):
        """Minimal fitted estimator predicting a smoothed baseline rate."""

        def __init__(self, rate: float) -> None:
            self.rate = rate

        def predict_risk(
            self, features: Features, *, horizons: Sequence[int] | None = None
        ) -> NDArray[np.float64]:
            return np.full(features.n_rows, self.rate, dtype=np.float64)

        def save(self, directory: str | os.PathLike[str]) -> None:
            (Path(directory) / "state.json").write_text(
                json.dumps({"rate": self.rate}), encoding="utf-8"
            )


    @register("mylab.PrevalenceModel")
    @dataclass(frozen=True, slots=True, kw_only=True)
    class PrevalenceModel(Estimator):
        """Custom estimator predicting smoothed outcome prevalence."""

        outcome_type: ClassVar[OutcomeType] = "binary"
        parallel_folds: ClassVar[bool] = True
        smoothing: float = 1.0

        def fit(self, training: TrainingData) -> FittedEstimator:
            n = training.outcome.size
            pos = float(training.outcome.sum())
            rate = (pos + self.smoothing) / (n + 2.0 * self.smoothing)
            return FittedPrevalenceModel(rate)

        def load_fitted(self, directory: str | os.PathLike[str]) -> FittedEstimator:
            data = json.loads((Path(directory) / "state.json").read_text(encoding="utf-8"))
            return FittedPrevalenceModel(float(data["rate"]))
    ```

!!! note "Running registered extensions at remote sites"
    List trusted extension packages in [`site.toml`](../reference/cli.md#site-file-sitetoml)
    (`extensions = ["mylab"]`), pass `extensions=["mylab"]` to `pg.run(...)` and `pg.check(...)`,
    or pass `--extensions mylab` on `prognos run --cache-only`. Only explicitly listed packages are
    imported when loading a study.

## Fast estimators for `PreparedSplit`

When benchmarking custom algorithms with `pg.prepare(...)` (see
**[Studies & large-scale benchmarks](studies.md#imperative-benchmarks-with-pgprepare-studyledger)**),
three optional hooks let your estimator share preprocessed folds, backend handles, and zero-copy
test scoring:

- **`Estimator.fit_prepared(prepared, ...)`** receives a training-only `PreparedTraining` holding
  the preprocessed CV folds and `full_train`. Use `fold.cached(key, factory)` and
  `prepared.cached(key, factory)` to memoize fold-isolated statistics across hyperparameter
  variants without leaking across folds or depending on execution order. Return `oof_risk` on
  `PreparedFit` so cross-validated evaluation works directly without refitting folds.
- **`prepared.cyclops_data(fold_index, model="lr" | "cox")`** returns a shared, read-only
  `CyclopsData` handle when your custom estimator builds on `ohdsi-cyclops` (warm starts are never
  shared across estimators).
- **`FittedEstimator.linear_weights()`** returns a
  `LinearWeights(intercept=..., covariate_ids=..., coefficients=...)` representing a **binary
  logistic-link** linear predictor (`sigmoid(intercept + x @ coefficients)`). `pg.predict(model, test_set)`
  automatically folds preprocessing into the weight vector and scores `PreparedTestSet` in one
  zero-copy pass. (Custom survival estimators without a Cox baseline step function fall back
  automatically to `predict_risk()`.)

```python
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

import prognos as pg
from prognos.extend import (
    Estimator,
    Features,
    FittedEstimator,
    LinearWeights,
    PreparedFit,
    PreparedTraining,
    PreprocessingStep,
    TrainingData,
)
from prognos.preprocessing import Impute, Normalize, RemoveRareCovariates


def _mean_diff_stats(
    training: TrainingData,
) -> tuple[float, NDArray[np.int64], NDArray[np.float64]]:
    x = training.features.to_csr()
    y = np.asarray(training.outcome, dtype=np.bool_)
    diff = (
        np.asarray(x[y].mean(axis=0), dtype=np.float64).ravel()
        - np.asarray(x[~y].mean(axis=0), dtype=np.float64).ravel()
    )
    prev = float(np.clip(y.mean(), 1e-6, 1.0 - 1e-6))
    cids = np.asarray(
        training.features.reference["covariate_id"].to_numpy(zero_copy_only=False),
        dtype=np.int64,
    )
    return float(np.log(prev / (1.0 - prev))), cids, diff


@dataclass(frozen=True, slots=True, kw_only=True)
class MeanDiffFitted(FittedEstimator):
    intercept: float
    covariate_ids: NDArray[np.int64]
    coefficients: NDArray[np.float64]

    def predict_risk(
        self, features: Features, *, horizons: Sequence[int] | None = None
    ) -> NDArray[np.float64]:
        scores = self.intercept + np.asarray(
            features.to_csr() @ self.coefficients, dtype=np.float64
        ).reshape(-1)
        return 1.0 / (1.0 + np.exp(-np.clip(scores, -35.0, 35.0)))

    def linear_weights(self) -> LinearWeights:
        return LinearWeights(
            intercept=self.intercept,
            covariate_ids=self.covariate_ids,
            coefficients=self.coefficients,
        )

    def save(self, directory: str | os.PathLike[str]) -> None:
        np.savez(
            Path(directory) / "weights.npz",
            intercept=np.array([self.intercept], dtype=np.float64),
            covariate_ids=self.covariate_ids,
            coefficients=self.coefficients,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class MeanDiffClassifier(Estimator):
    shrinkage: float = 0.2

    def default_preprocessing(self) -> tuple[PreprocessingStep, ...]:
        # Match pg.LogisticRegression()'s defaults so both share one PreparedSplit without warnings.
        return (
            RemoveRareCovariates(min_fraction=0.001),
            Normalize(method="max"),
            Impute(method="median", add_indicator=True),
        )

    def fit(self, training: TrainingData) -> FittedEstimator:
        intercept, cids, diff = _mean_diff_stats(training)
        return MeanDiffFitted(
            intercept=intercept,
            covariate_ids=cids,
            coefficients=diff * self.shrinkage,
        )

    def fit_prepared(
        self,
        prepared: PreparedTraining,
        *,
        tuning: pg.Tuning,
        horizons: Sequence[int] | None,
        seed: int,
        threads: int,
    ) -> PreparedFit:
        # Compute fold-isolated statistics once per fold and assemble out-of-fold risks.
        oof: NDArray[np.float64] | None = None
        if prepared.folds:
            oof = np.empty(prepared.full_train.features.n_rows, dtype=np.float64)
            for fold in prepared.folds:
                f_int, f_cids, f_diff = fold.cached(
                    "mean_diff_fold", lambda f: _mean_diff_stats(f.train)
                )
                fold_fitted = MeanDiffFitted(
                    intercept=f_int,
                    covariate_ids=f_cids,
                    coefficients=f_diff * self.shrinkage,
                )
                oof[fold.held_out_indices] = fold_fitted.predict_risk(fold.held_out)

        # Compute full-training statistics once across all shrinkage variants.
        intercept, cids, diff = prepared.cached(
            "mean_diff_full", lambda tr: _mean_diff_stats(tr.full_train)
        )
        return PreparedFit(
            fitted_estimator=MeanDiffFitted(
                intercept=intercept,
                covariate_ids=cids,
                coefficients=diff * self.shrinkage,
            ),
            oof_risk=oof,
        )

    def load_fitted(self, directory: str | os.PathLike[str]) -> FittedEstimator:
        loaded = np.load(Path(directory) / "weights.npz")
        return MeanDiffFitted(
            intercept=float(loaded["intercept"][0]),
            covariate_ids=loaded["covariate_ids"],
            coefficients=loaded["coefficients"],
        )
```
