"""Lightweight smoke tests running end-to-end against shared OHDSI test servers.

Activated automatically per platform when the corresponding HADES ``CDM5_*`` environment
variables are set; skipped cleanly otherwise. Keeps server load minimal (~30 persons,
single bounded extraction, no full-vocabulary scans or redundant shuffles).
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from datetime import date
from typing import cast

import pyarrow as pa
import pytest

import prognos as pg
from prognos._db.connection import ScratchSpace
from prognos._errors import DatabaseError
from prognos.covariates import (
    CohortPresence,
    ConceptCounts,
    Concepts,
    CovariateAnalysis,
    Covariates,
    Demographics,
    Events,
    MeasurementValues,
    RiskScore,
    Window,
)

from ._ohdsi_servers import (
    PlatformName,
    discover_ohdsi_server,
    drop_test_cohorts,
    make_cohort_table_name,
    missing_env_message,
    open_ohdsi_server,
    populate_test_cohorts,
)

pytestmark = pytest.mark.ohdsi_servers

_PLATFORMS: tuple[PlatformName, ...] = ("postgresql", "sqlserver", "databricks")


@pytest.fixture(
    scope="module",
    params=_PLATFORMS,
    ids=("ohdsi_pg", "ohdsi_mssql", "ohdsi_dbx"),
)
def ohdsi_cdm(request: pytest.FixtureRequest) -> Iterator[tuple[PlatformName, pg.CdmDatabase]]:
    """Open an OHDSI test server and populate a tiny disposable ~30-person cohort table."""
    platform = cast(PlatformName, request.param)
    config = discover_ohdsi_server(platform)
    if config is None:
        pytest.skip(missing_env_message(platform))
    if "PYTEST_XDIST_WORKER" in os.environ:
        raise pytest.UsageError(
            "OHDSI test-server smoke tests hit shared remote servers and must run sequentially; "
            "re-run with `-n 0` (e.g. `uv run pytest -n 0 -m ohdsi_servers -v`)."
        )
    cohort_table = make_cohort_table_name()
    with open_ohdsi_server(config, cohort_table=cohort_table) as cdm:
        n_target, n_outcome, _ = populate_test_cohorts(cdm)
        assert n_target >= 5
        assert n_outcome >= 1
        try:
            yield platform, cdm
        finally:
            drop_test_cohorts(cdm)


def test_connect_and_introspect(ohdsi_cdm: tuple[PlatformName, pg.CdmDatabase]) -> None:
    _, cdm = ohdsi_cdm
    assert cdm.source.name
    assert cdm._adapter.table_exists(cdm.cdm_schema, "person")
    assert not cdm._adapter.table_exists(cdm.cdm_schema, "prognos_no_such_table_xyz")
    assert cdm._adapter.table_exists(cdm.cohort_schema, cdm.cohort_table)


def test_scratch_space_upload_and_cleanup(ohdsi_cdm: tuple[PlatformName, pg.CdmDatabase]) -> None:
    _, cdm = ohdsi_cdm
    adapter = cdm._adapter
    d = adapter.dialect
    n_rows = 5
    upload_table = pa.table(
        {
            "id": pa.array(list(range(n_rows)), pa.int64()),
            "score": pa.array([None, 0.25, 0.5, 0.75, 1.0], pa.float64()),
            "label": pa.array([None, "item's_1", "b", "c", "d"], pa.string()),
            "seen_date": pa.array([date(2020, 1, 1 + i) for i in range(n_rows)], pa.date32()),
        }
    )

    with ScratchSpace(adapter) as scratch:
        sel_ref = scratch.create(
            "sel_test",
            d.select_limit(
                f"{d.cast('person_id', 'bigint')} AS person_id",
                f"FROM {d.qualify(cdm.cdm_schema, 'person')}",
                5,
            ),
        )
        sel_rows = adapter.fetch_arrow(f"SELECT person_id FROM {sel_ref}")
        assert sel_rows.num_rows <= 5

        up_ref = scratch.upload("up_test", upload_table)
        fetched_rows = sorted(
            adapter.fetch_arrow(f"SELECT * FROM {up_ref}").to_pylist(),
            key=lambda row: int(row["id"]),
        )
        assert len(fetched_rows) == n_rows
        assert [int(row["id"]) for row in fetched_rows] == list(range(n_rows))
        assert fetched_rows[0]["label"] is None
        assert fetched_rows[1]["label"] == "item's_1"

        len_row = adapter.fetch_arrow(
            d.select_limit(f"{d.string_length(d.literal('abcd'))} AS n", f"FROM {up_ref}", 1)
        )
        assert int(len_row.column("n").to_pylist()[0]) == 4

        batched_rows = sum(
            batch.num_rows
            for batch in adapter.fetch_batches(f"SELECT id FROM {up_ref}", batch_size=2)
        )
        assert batched_rows == n_rows

    with pytest.raises(DatabaseError):
        adapter.fetch_arrow(f"SELECT 1 FROM {up_ref}")


def test_minimal_extract_covers_sql_templates(
    ohdsi_cdm: tuple[PlatformName, pg.CdmDatabase],
) -> None:
    platform, cdm = ohdsi_cdm
    problem = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(2),
        time_at_risk=pg.TimeAtRisk(1, 180),
        min_prior_observation=90,
    )
    analyses: list[CovariateAnalysis] = [
        Demographics(
            age="five_year_groups",
            sex=True,
            race=True,
            ethnicity=True,
            index_year=True,
            index_month=True,
        ),
        Concepts(domain="condition", window=Window(-90, -1)),
        MeasurementValues(aggregate="last", window=Window(-90, -1)),
        CohortPresence(cohorts=[pg.Cohort(3)], window=Window(-90, 0)),
    ]
    if platform != "databricks":
        analyses.extend(
            [
                Concepts(domain="drug", eras=True, ancestors=False, window=Window(-90, -1)),
                ConceptCounts(domain="condition", window=Window(-90, -1)),
                MeasurementValues(as_range_groups=True, window=Window(-90, -1)),
                RiskScore(score="charlson", window=Window(-90, -1)),
                Events(domains=["condition"], window=Window(-90, -1)),
            ]
        )
    cov = Covariates(analyses=analyses)
    # cache=None skips full-table CDM row counts and cohort fingerprinting on shared servers.
    data = pg.extract(problem, cdm, covariates=cov, cache=None)
    assert data.population.num_rows >= 5
    assert sum(1 for o in data.population.column("outcome").to_pylist() if o) >= 1
    assert data.covariate_data.to_arrow().num_rows > 0
    assert data.covariate_data.reference.num_rows > 0

    found = set(data.covariate_data.reference.column("analysis").to_pylist())
    assert any(a.startswith("CohortPresence") for a in found)
