"""Preprocessing parity with R PatientLevelPrediction on the Eunomia P1a fixtures.

R's ``tidyCovariateData`` on the training rows (``minFraction = 0.001``, redundancy
removal, ``maxValue`` normalisation) is reproduced from R's inputs: ``covariates``,
``covariate_ref``, ``analysis_ref`` and ``lasso_split``. R deletes a covariate when its
count is below ``floor(minFraction * n)``; prognos keeps one when its share is at least
``min_fraction``. The test therefore passes ``floor(0.001 * n) / n``, which is the same
threshold.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from prognos.extend import Features, FittedStep, TrainingData
from prognos.preprocessing import (
    Normalize,
    PreprocessingStep,
    RemoveRareCovariates,
    RemoveRedundantCovariates,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures/eunomia-p1a"
RTOL = 1e-12

pytestmark = pytest.mark.skipif(not FIXTURES.is_dir(), reason="R parity fixtures not present")


def _read(name: str) -> pa.Table:
    return pq.read_table(FIXTURES / f"{name}.parquet")


def _training_features() -> Features:
    split = _read("lasso_split")
    train_rows = pc.filter(split["rowId"], pc.greater(split["index"], 0))
    covariates = _read("covariates")
    covariates = covariates.filter(pc.is_in(covariates["rowId"], value_set=train_rows))
    table = pa.table(
        {
            "row_id": pc.cast(covariates["rowId"], pa.int64()),
            "covariate_id": pc.cast(covariates["covariateId"], pa.int64()),
            "value": covariates["covariateValue"],
        }
    )
    ref = _read("covariate_ref")
    analyses = _read("analysis_ref")
    binary = dict(
        zip(analyses["analysisId"].to_pylist(), analyses["isBinary"].to_pylist(), strict=True)
    )
    reference = pa.table(
        {
            "covariate_id": pc.cast(ref["covariateId"], pa.int64()),
            "analysis": [str(int(a)) for a in ref["analysisId"].to_pylist()],
            "is_binary": [binary[a] == "Y" for a in ref["analysisId"].to_pylist()],
        }
    )
    features = Features.from_arrow(table, reference)
    # Every training row has covariates here, so no row is lost by building from them.
    assert features.n_rows == len(train_rows)
    return features


def _fit(steps: list[PreprocessingStep], features: Features) -> tuple[list[FittedStep], Features]:
    fitted = []
    for step in steps:
        training = TrainingData(
            features=features,
            outcome=np.zeros(features.n_rows, dtype=np.bool_),
            days_at_risk=np.ones(features.n_rows, dtype=np.int64),
            validation=None,
            seed=0,
            threads=1,
        )
        fit = step.fit(training)
        features = fit.transform(features)
        fitted.append(fit)
    return fitted, features


def test_preprocessing_reproduces_r_tidy_covariates_on_training_rows() -> None:
    features = _training_features()
    n = features.n_rows
    steps: list[PreprocessingStep] = [
        RemoveRedundantCovariates(),
        RemoveRareCovariates(min_fraction=math.floor(0.001 * n) / n),
        Normalize(method="max"),
    ]
    fitted, out = _fit(steps, features)
    r_state = json.loads((FIXTURES / "lasso_preprocess.json").read_text())

    present = set(pc.unique(_read("covariates")["covariateId"]).cast(pa.int64()).to_pylist()) & set(
        features.to_arrow()["covariate_id"].to_pylist()
    )
    redundant = set(fitted[0].state()["removed_covariate_ids"]) & present
    assert redundant == {int(i) for i in r_state["deletedRedundantCovariateIds"]}
    rare = set(fitted[1].state()["removed_covariate_ids"])
    assert rare == {int(i) for i in r_state["deletedInfrequentCovariateIds"]}

    r_factors = _read("lasso_preprocess_norm_factors")
    expected = dict(
        zip(
            pc.cast(r_factors["covariateId"], pa.int64()).to_pylist(),
            r_factors["maxValue"].to_pylist(),
            strict=True,
        )
    )
    state = fitted[2].state()
    ours = dict(zip(state["covariate_ids"], state["factors"], strict=True))
    assert ours.keys() == expected.keys()
    np.testing.assert_allclose(
        [ours[k] for k in sorted(expected)], [expected[k] for k in sorted(expected)], rtol=RTOL
    )

    # R keeps records whose value is 0 (1974 of them here); Features.to_arrow does not
    # list zeros. The matrices are the same either way.
    r_out = _read("lasso_train_covariates_preprocessed")
    r_out = r_out.filter(pc.not_equal(r_out["covariateValue"], 0))
    r_keys = np.lexsort((r_out["covariateId"].to_numpy(), r_out["rowId"].to_numpy()))
    table = out.to_arrow()
    keys = np.lexsort((table["covariate_id"].to_numpy(), table["row_id"].to_numpy()))
    np.testing.assert_array_equal(
        table["row_id"].to_numpy()[keys], r_out["rowId"].to_numpy()[r_keys].astype(np.int64)
    )
    np.testing.assert_array_equal(
        table["covariate_id"].to_numpy()[keys],
        r_out["covariateId"].to_numpy()[r_keys].astype(np.int64),
    )
    np.testing.assert_allclose(
        table["value"].to_numpy()[keys], r_out["covariateValue"].to_numpy()[r_keys], rtol=RTOL
    )
