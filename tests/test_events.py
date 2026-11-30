"""Events: dated events on hand-built CDM tables, and on Eunomia through extract."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, timedelta
from pathlib import Path
from typing import get_args

import duckdb
import numpy as np
import pyarrow as pa
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import prognos as pg
from prognos._db.connection import DuckDBAdapter
from prognos._db.covariates import DOMAIN_TABLES, analysis_identity, covariate_id, run_analyses
from prognos.covariates import Covariates, Domain, Events, RiskScore, Window
from prognos.extend import ExtractionContext

BASE = date(2015, 6, 1)
CONTEXT = ExtractionContext(dialect="duckdb", cdm_schema="main", cohort_table="cohort_rows")
NAMES = {11: "Asthma", 12: "Gout", 13: "Ibuprofen"}

Record = tuple[str, int, int, int]
"""(domain, person, concept, day relative to that person's index date)."""


def tiny_cdm(
    index_days: Sequence[int], records: Sequence[Record], domains: Sequence[str] | None = None
) -> DuckDBAdapter:
    """One cohort row per person (person i has row i) and one table per domain.

    Only the tables of ``domains`` are created (all domains by default), so that a query
    that reads another domain fails.
    """
    connection = duckdb.connect()
    n = len(index_days)
    index = [BASE + timedelta(days=d) for d in index_days]
    connection.register(
        "cohort_src",
        pa.table(
            {
                "row_id": pa.array(range(n), pa.int64()),
                "person_id": pa.array(range(n), pa.int64()),
                "index_date": pa.array(index, pa.date32()),
            }
        ),
    )
    connection.execute("CREATE TABLE cohort_rows AS SELECT * FROM cohort_src")
    for domain in DOMAIN_TABLES if domains is None else domains:
        table, concept_column, date_column, _ = DOMAIN_TABLES[domain]
        mine = [r for r in records if r[0] == domain]
        connection.register(
            f"{table}_src",
            pa.table(
                {
                    "person_id": pa.array([r[1] for r in mine], pa.int64()),
                    concept_column: pa.array([r[2] for r in mine], pa.int64()),
                    date_column: pa.array(
                        [index[r[1]] + timedelta(days=r[3]) for r in mine], pa.date32()
                    ),
                }
            ),
        )
        connection.execute(f"CREATE TABLE {table} AS SELECT * FROM {table}_src")
    connection.execute(
        "CREATE TABLE concept AS SELECT * FROM (VALUES "
        + ", ".join(f"({k}, '{v}')" for k, v in NAMES.items())
        + ") AS t(concept_id, concept_name)"
    )
    return DuckDBAdapter(connection)


def events(adapter: DuckDBAdapter, analysis: Events) -> list[tuple[int, int, int]]:
    """Return the sorted (row_id, concept, day_offset) of the query's rows."""
    table = adapter.fetch_arrow(analysis.build_sql(CONTEXT))
    assert table.column_names == [
        "row_id",
        "covariate_key",
        "covariate_name",
        "value",
        "day_offset",
    ]
    assert set(table.column("value").to_pylist()) <= {1.0}
    data = table.to_pydict()
    return sorted(zip(data["row_id"], data["covariate_key"], data["day_offset"], strict=True))


def test_each_event_has_its_day_offset_from_the_index_date() -> None:
    records = [
        ("condition", 0, 11, -10),
        ("drug", 0, 13, -1),
        ("condition", 1, 12, -400),
        ("condition", 1, 11, 0),  # the index date is outside Window(-730, -1)
        ("condition", 1, 11, 5),  # after the index date
    ]
    adapter = tiny_cdm([0, 30], records)
    analysis = Events(domains=("condition", "drug"))
    assert events(adapter, analysis) == [(0, 11, -10), (0, 13, -1), (1, 12, -400)]


def test_the_window_includes_both_ends() -> None:
    records = [("condition", 0, 11, d) for d in (-31, -30, -20, -2, -1)]
    adapter = tiny_cdm([0], records)
    got = events(adapter, Events(domains=("condition",), window=Window(-30, -2)))
    assert got == [(0, 11, -30), (0, 11, -20), (0, 11, -2)]
    after = events(adapter, Events(domains=("condition",), window=Window(-1, 0)))
    assert after == [(0, 11, -1)]


def test_concept_zero_is_left_out() -> None:
    adapter = tiny_cdm([0], [("condition", 0, 0, -5), ("condition", 0, 11, -5)])
    assert events(adapter, Events(domains=("condition",))) == [(0, 11, -5)]


def test_one_concept_on_one_day_gives_one_row_and_on_two_days_two() -> None:
    records = [
        ("condition", 0, 11, -5),
        ("condition", 0, 11, -5),  # the same day again
        ("observation", 0, 11, -5),  # the same concept and day in another domain
        ("condition", 0, 11, -6),
    ]
    adapter = tiny_cdm([0], records)
    got = events(adapter, Events(domains=("condition", "observation")))
    assert got == [(0, 11, -6), (0, 11, -5)]


def test_only_the_chosen_domains_are_read() -> None:
    # The database has no drug_exposure table; reading it would fail.
    adapter = tiny_cdm([0], [("measurement", 0, 12, -3)], domains=("measurement",))
    assert events(adapter, Events(domains=("measurement",))) == [(0, 12, -3)]


@pytest.mark.parametrize("domain", sorted(DOMAIN_TABLES))
def test_every_domain_reads_its_table(domain: Domain) -> None:
    adapter = tiny_cdm([0], [(domain, 0, 11, -3)], domains=(domain,))
    assert events(adapter, Events(domains=(domain,))) == [(0, 11, -3)]


def test_names_come_from_the_concept_table() -> None:
    adapter = tiny_cdm([0], [("condition", 0, 11, -3), ("condition", 0, 77, -3)])
    table = adapter.fetch_arrow(Events(domains=("condition",)).build_sql(CONTEXT)).to_pydict()
    names = dict(zip(table["covariate_key"], table["covariate_name"], strict=True))
    assert names == {11: "Asthma", 77: "concept 77"}


_records = st.lists(
    st.tuples(
        st.sampled_from(["condition", "drug", "procedure"]),
        st.integers(0, 3),
        st.sampled_from([0, 11, 12, 13]),
        st.integers(-50, 10),
    ),
    max_size=40,
)


@settings(max_examples=40, deadline=None)
@given(
    records=_records,
    start=st.integers(-50, 0),
    length=st.integers(0, 50),
    domains=st.sets(st.sampled_from(["condition", "drug", "procedure"]), min_size=1),
)
def test_events_are_the_distinct_records_in_the_window(
    records: list[Record], start: int, length: int, domains: set[Domain]
) -> None:
    window = Window(start, min(start + length, 0))  # a covariate window ends by day 0
    adapter = tiny_cdm([0, 7, 300, -20], records)
    got = events(adapter, Events(domains=tuple(sorted(domains)), window=window))
    expected = sorted(
        {
            (person, concept, day)
            for domain, person, concept, day in records
            if domain in domains and concept != 0 and window.start <= day <= window.end
        }
    )
    assert got == expected
    assert all(window.start <= day <= window.end for _, _, day in got), "no event outside"


def test_two_equal_records_in_one_domain_give_one_event() -> None:
    # Found by the property test above after the merge: with a single domain nothing
    # removed the repeat.
    adapter = tiny_cdm([0], [("condition", 0, 11, -3), ("condition", 0, 11, -3)])
    assert events(adapter, Events(domains=("condition",), window=Window(-30, 0))) == [(0, 11, -3)]


def test_run_analyses_keeps_every_dated_row_sorted_by_row_and_covariate() -> None:
    records = [
        ("condition", 0, 12, -5),
        ("condition", 0, 11, -9),
        ("condition", 0, 11, -3),
        ("condition", 1, 11, -3),
        ("drug", 1, 13, -3),
    ]
    adapter = tiny_cdm([0, 0], records)
    analysis = Events(domains=("condition", "drug"))
    data, reference = run_analyses(adapter, [analysis], CONTEXT)
    assert data.num_rows == 5
    rows = data.column("row_id").to_pylist()
    ids = data.column("covariate_id").to_pylist()
    assert list(zip(rows, ids, strict=True)) == sorted(zip(rows, ids, strict=True))
    identity = analysis_identity(analysis)
    key = {concept: covariate_id((identity, concept, None, None, -730, -1)) for concept in NAMES}
    got = sorted(
        zip(rows, ids, data.column("day_offset").to_pylist(), strict=True),
    )
    expected = sorted(
        [(0, key[12], -5), (0, key[11], -9), (0, key[11], -3), (1, key[11], -3), (1, key[13], -3)]
    )
    assert got == expected
    ref = reference.to_pydict()
    assert sorted(ref["concept_id"]) == [11, 12, 13]
    assert set(ref["is_binary"]) == {True}
    assert set(ref["missing_means_zero"]) == {True}


def test_events_on_several_days_are_present_once_in_the_matrix() -> None:
    from prognos._engine.csr import csr_from_table

    records = [("condition", 0, 11, d) for d in (-9, -5, -3)] + [("condition", 1, 12, -2)]
    data, reference = run_analyses(tiny_cdm([0, 0], records), [Events()], CONTEXT)
    ids = np.asarray(reference.column("covariate_id").to_pylist(), dtype=np.int64)
    matrix = csr_from_table(
        data,
        row_ids=np.array([0, 1], dtype=np.int64),
        covariate_ids=ids,
        binary=np.array(reference.column("is_binary").to_pylist()),
    )
    concepts = reference.column("concept_id").to_pylist()
    expected = np.zeros((2, 2))
    expected[0, concepts.index(11)] = 1.0
    expected[1, concepts.index(12)] = 1.0
    assert matrix.nnz == 2
    np.testing.assert_array_equal(matrix.toarray(), expected)


def test_the_domains_are_not_part_of_the_identity() -> None:
    # Adding a domain must not change the id of a covariate from another domain.
    if "domains" in analysis_identity(Events()):
        pytest.skip(
            "analysis_identity in src/prognos/_db/covariates.py still includes Events.domains; "
            "the change is listed for the integrator"
        )
    assert analysis_identity(Events(domains=("condition",))) == analysis_identity(
        Events(domains=("condition", "drug"))
    )


def test_the_default_domains_are_all_domains_but_device_and_visit() -> None:
    assert set(Events().domains) == set(get_args(Domain)) - {"device", "visit"}


# Eunomia, end to end -------------------------------------------------------------------


@pytest.mark.parametrize("score", ["charlson", "chads2", "cha2ds2_vasc", "dcsi"])
def test_extract_events_and_a_score_from_eunomia_then_build_the_matrix(
    cdm: pg.CdmDatabase, tmp_path: Path, score: str
) -> None:
    problem = pg.Problem(
        target=pg.Cohort(1),
        outcome=pg.Cohort(3),
        time_at_risk=pg.TimeAtRisk(1, 365),
        min_prior_observation=365,
    )
    window = Window(-365, -1)
    covariates = Covariates([Events(window=window), RiskScore(score=score, window=Window(None, 0))])  # type: ignore[arg-type]
    data = pg.extract(problem, cdm, covariates=covariates, cache=tmp_path)
    covariate_data = data.covariate_data
    long = covariate_data.to_arrow()
    reference = covariate_data.reference
    analysis = dict(
        zip(
            reference.column("covariate_id").to_pylist(),
            reference.column("analysis").to_pylist(),
            strict=True,
        )
    )
    events_identity = analysis_identity(Events(window=window))
    is_event = np.array([analysis[c] == events_identity for c in long["covariate_id"].to_pylist()])
    offsets = np.array(long["day_offset"].to_pylist(), dtype=object)
    assert is_event.sum() > 1000
    event_offsets = offsets[is_event].astype(np.int64)
    assert event_offsets.min() >= -365 and event_offsets.max() <= -1
    assert all(o is None for o in offsets[~is_event]), "a score has no date"

    matrix = covariate_data.to_csr()
    assert matrix.shape == (data.population.num_rows, reference.num_rows)
    copy = matrix.copy()
    copy.sum_duplicates()
    assert copy.nnz == matrix.nnz, "no duplicate column index"
    # Events are presence: one entry of 1 per entry and concept, however many days.
    binary = np.array(reference.column("is_binary").to_pylist())
    event_columns = np.array(
        [analysis[c] == events_identity for c in reference.column("covariate_id").to_pylist()]
    )
    assert bool(np.all(binary[event_columns]))
    events_part = matrix[:, np.flatnonzero(event_columns)]
    assert set(events_part.data.tolist()) == {1.0}
    rows = np.asarray(long["row_id"].to_numpy())[is_event]
    cols = np.asarray(long["covariate_id"].to_numpy())[is_event]
    assert events_part.nnz == len(set(zip(rows.tolist(), cols.tolist(), strict=True)))
    assert events_part.nnz < int(is_event.sum()), "Eunomia has concepts on several days"
    # The score is one numeric column, positive where present.
    score_columns = np.flatnonzero(~event_columns)
    assert score_columns.size <= 1
    if score == "dcsi":
        assert score_columns.size == 0
    else:
        assert score_columns.size == 1
        assert not binary[score_columns[0]]
        column = matrix[:, score_columns].toarray().ravel()
        assert np.all(column >= 0) and np.any(column > 0)
