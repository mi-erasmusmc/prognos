"""The covariate SQL on tiny CDM tables in an in-memory DuckDB."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import duckdb
import pyarrow as pa
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from prognos._db import covariates as covariate_sql
from prognos._db.connection import DuckDBAdapter
from prognos._db.covariates import analysis_identity, covariate_id, run_analyses
from prognos._errors import DataError, SpecError
from prognos.covariates import Concepts, Demographics, Window
from prognos.extend import ExtractionContext

BASE = date(2015, 6, 1)
CONTEXT = ExtractionContext(dialect="duckdb", cdm_schema="main", cohort_table="cohort_rows")


def tiny_cdm(
    index_days: list[int],
    records: list[tuple[int, int, int, int]],
    people: list[tuple[int, int, int]] | None = None,
) -> DuckDBAdapter:
    """One cohort row per person (person i has row i); records are (row, concept, start, length)."""
    connection = duckdb.connect()
    n = len(index_days)
    people = people or [(1970, 8532, 0)] * n
    connection.register(
        "cohort_src",
        pa.table(
            {
                "row_id": pa.array(range(n), pa.int64()),
                "person_id": pa.array(range(n), pa.int64()),
                "index_date": pa.array([BASE + timedelta(days=d) for d in index_days], pa.date32()),
            }
        ),
    )
    connection.execute("CREATE TABLE cohort_rows AS SELECT * FROM cohort_src")
    connection.register(
        "person_src",
        pa.table(
            {
                "person_id": pa.array(range(n), pa.int64()),
                "year_of_birth": pa.array([p[0] for p in people], pa.int64()),
                "gender_concept_id": pa.array([p[1] for p in people], pa.int64()),
                "race_concept_id": pa.array([p[2] for p in people], pa.int64()),
                "ethnicity_concept_id": pa.array([0] * n, pa.int64()),
            }
        ),
    )
    connection.execute("CREATE TABLE person AS SELECT * FROM person_src")
    starts = [BASE + timedelta(days=index_days[r] + s) for r, _, s, _ in records]
    ends = [
        start + timedelta(days=length)
        for start, (_, _, _, length) in zip(starts, records, strict=True)
    ]
    persons = pa.array([r for r, _, _, _ in records], pa.int64())
    concepts = pa.array([c for _, c, _, _ in records], pa.int64())
    connection.register(
        "events",
        pa.table(
            {
                "person_id": persons,
                "concept_id": concepts,
                "start_date": pa.array(starts, pa.date32()),
                "end_date": pa.array(ends, pa.date32()),
            }
        ),
    )
    connection.execute(
        "CREATE TABLE condition_occurrence AS SELECT person_id, concept_id AS "
        "condition_concept_id, start_date AS condition_start_date FROM events"
    )
    connection.execute(
        "CREATE TABLE drug_era AS SELECT person_id, concept_id AS drug_concept_id, "
        "start_date AS drug_era_start_date, end_date AS drug_era_end_date FROM events"
    )
    connection.execute(
        "CREATE TABLE concept AS SELECT * FROM (VALUES "
        "(11, 'Asthma', 'Condition', 'SNOMED', 'Clinical Finding', 'S', 'c11'), "
        "(12, 'Gout', 'Condition', 'SNOMED', 'Clinical Finding', 'S', 'c12'), "
        "(13, 'Ibuprofen', 'Drug', 'RxNorm', 'Ingredient', 'S', 'c13'), "
        "(8527, 'White', 'Race', 'Race', 'Race', 'S', 'c8527'), "
        "(441840, 'Clinical finding', 'Condition', 'SNOMED', 'Clinical Finding', 'S', 'c0')"
        ") AS t(concept_id, concept_name, domain_id, vocabulary_id, concept_class_id, "
        "standard_concept, concept_code)"
    )
    connection.execute(
        "CREATE TABLE concept_ancestor AS SELECT * FROM (VALUES (11, 11, 0), (11, 12, 1), "
        "(12, 12, 0), (13, 13, 0), (441840, 11, 3), (441840, 12, 4)"
        ") AS t(ancestor_concept_id, descendant_concept_id, min_levels_of_separation)"
    )
    return DuckDBAdapter(connection)


def pairs(adapter: DuckDBAdapter, sql: str) -> set[tuple[int, int]]:
    result = adapter.fetch_arrow(sql)
    return set(
        zip(
            result.column("row_id").to_pylist(),
            result.column("covariate_key").to_pylist(),
            strict=True,
        )
    )


record = st.tuples(
    st.integers(0, 3), st.sampled_from([11, 12, 13]), st.integers(-500, 50), st.integers(0, 60)
)
window = st.tuples(st.one_of(st.none(), st.integers(-400, -1)), st.integers(-60, 0)).filter(
    lambda w: w[0] is None or w[0] <= w[1]
)


@settings(max_examples=60, deadline=None)
@given(
    index_days=st.lists(st.integers(0, 100), min_size=4, max_size=4),
    records=st.lists(record, max_size=25),
    bounds=window,
)
def test_no_covariate_comes_from_a_record_dated_after_its_window_end(
    index_days: list[int], records: list[tuple[int, int, int, int]], bounds: tuple[int | None, int]
) -> None:
    start, end = bounds
    adapter = tiny_cdm(index_days, records)
    occurrence = Concepts(domain="condition", window=Window(start, end))
    eras = Concepts(domain="drug", window=Window(start, end), eras=True)
    lowest = -(10**6) if start is None else start
    expected_occurrence = {(r, c) for r, c, s, _ in records if lowest <= s <= end}
    expected_eras = {(r, c) for r, c, s, length in records if s <= end and s + length >= lowest}
    assert pairs(adapter, occurrence.build_sql(CONTEXT)) == expected_occurrence
    assert pairs(adapter, eras.build_sql(CONTEXT)) == expected_eras


def test_in_window_and_overlaps_window_write_conditions_on_the_index_date() -> None:
    condition = CONTEXT.in_window("x.d", Window(-30, -1))
    assert "x.d >=" in condition and "x.d <=" in condition and "c.index_date" in condition
    assert ">=" not in CONTEXT.in_window("x.d", Window(None, -1))
    overlap = CONTEXT.overlaps_window("x.s", "x.e", Window(-30, -1))
    assert "x.s <=" in overlap and "x.e >=" in overlap


def test_concepts_with_ancestors_add_a_covariate_for_each_group() -> None:
    adapter = tiny_cdm([0], [(0, 12, -5, 0)])
    analysis = Concepts(domain="condition", window=Window(-30, -1), ancestors=True)
    assert pairs(adapter, analysis.build_sql(CONTEXT)) == {(0, 11), (0, 12)}


def test_eras_for_a_domain_without_an_era_table_raise() -> None:
    with pytest.raises(SpecError):
        Concepts(domain="procedure", eras=True).build_sql(CONTEXT)


def test_demographics_encode_age_groups_sex_race_and_index_dates() -> None:
    adapter = tiny_cdm([0, 0], [], people=[(1972, 8507, 8527), (1990, 8532, 0)])
    analysis = Demographics(race=True, index_year=True, index_month=True)
    data, reference = run_analyses(adapter, [analysis], CONTEXT)
    names = dict(
        zip(
            reference.column("covariate_id").to_pylist(),
            reference.column("name").to_pylist(),
            strict=True,
        )
    )
    by_row: dict[int, set[str]] = {}
    for row in data.to_pylist():
        by_row.setdefault(row["row_id"], set()).add(names[row["covariate_id"]])
    assert by_row[0] == {
        "age group: 40-44",
        "sex = male",
        "race = White",
        "index year: 2015",
        "index month: 6",
    }
    assert by_row[1] == {"age group: 25-29", "sex = female", "index year: 2015", "index month: 6"}


def test_age_in_years_is_a_numeric_covariate() -> None:
    adapter = tiny_cdm([0], [], people=[(1975, 8507, 0)])
    data, reference = run_analyses(adapter, [Demographics(age="years", sex=False)], CONTEXT)
    assert data.column("value").to_pylist() == [40.0]
    assert reference.column("is_binary").to_pylist() == [False]


def test_run_analyses_sorts_by_row_and_covariate_and_builds_the_reference() -> None:
    adapter = tiny_cdm(
        [0, 10, 20], [(2, 11, -3, 0), (0, 13, -3, 0), (0, 11, -2, 0), (1, 12, -9, 0)]
    )
    analyses = [Demographics(), Concepts(domain="condition", window=Window(-30, -1))]
    data, reference = run_analyses(adapter, analyses, CONTEXT)
    keys = list(
        zip(data.column("row_id").to_pylist(), data.column("covariate_id").to_pylist(), strict=True)
    )
    assert keys == sorted(keys)
    assert data.schema.field("row_id").type == pa.int32()
    assert data.schema.field("value").type == pa.float32()
    ids = reference.column("covariate_id").to_pylist()
    assert ids == sorted(ids) and set(data.column("covariate_id").to_pylist()) == set(ids)
    asthma = reference.filter(pa.compute.equal(reference.column("concept_id"), 11)).to_pylist()[0]
    assert asthma["name"] == "condition occurrence (days -30 to -1): Asthma"
    expected = covariate_id((analysis_identity(analyses[1]), 11, None, None, -30, -1))
    assert asthma["covariate_id"] == expected


def test_covariate_id_is_63_bits_and_stable() -> None:
    key = ("Concepts{}", 11, None, None, -365, -1)
    assert covariate_id(key) == covariate_id(list(key))
    assert 0 <= covariate_id(key) < 2**63
    assert covariate_id(key) != covariate_id(("Concepts{}", 11, None, None, -30, -1))


def test_a_covariate_id_collision_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = tiny_cdm([0], [(0, 11, -3, 0), (0, 12, -3, 0)])
    monkeypatch.setattr(covariate_sql, "covariate_id", lambda key: 42)
    with pytest.raises(DataError, match="collided"):
        run_analyses(adapter, [Concepts(domain="condition", window=Window(-30, -1))], CONTEXT)


def test_two_analyses_producing_the_same_covariate_raise() -> None:
    adapter = tiny_cdm([0], [(0, 11, -3, 0)])
    same = Concepts(domain="condition", window=Window(-30, -1))
    with pytest.raises(DataError, match="same covariate"):
        run_analyses(
            adapter,
            [same, Concepts(name="again", domain="condition", window=Window(-30, -1))],
            CONTEXT,
        )


def test_excluded_concepts_and_their_descendants_are_not_covariates() -> None:
    adapter = tiny_cdm([0], [(0, 11, -3, 0), (0, 12, -3, 0), (0, 13, -3, 0)])
    analyses: list[Any] = [Concepts(domain="condition", window=Window(-30, -1))]
    _, reference = run_analyses(adapter, analyses, CONTEXT, exclude_concepts=[11])
    assert reference.column("concept_id").to_pylist() == [13]
    _, reference = run_analyses(
        adapter, analyses, CONTEXT, exclude_concepts=[11], exclude_descendants=False
    )
    assert sorted(reference.column("concept_id").to_pylist()) == [12, 13]


def test_race_and_ethnicity_with_the_same_concept_are_two_covariates() -> None:
    # Found by the milestone 2 review: both were keyed by the concept alone, so an ETL
    # that stores one concept in both columns merged them into one covariate.
    adapter = tiny_cdm([0], [], people=[(1972, 8507, 8527)])
    adapter.execute("UPDATE person SET ethnicity_concept_id = race_concept_id")
    analysis = Demographics(age="none", sex=False, race=True, ethnicity=True)
    data, reference = run_analyses(adapter, [analysis], CONTEXT)
    rows = sorted(
        (r["name"], r["concept_id"], r["value_concept_id"]) for r in reference.to_pylist()
    )
    assert rows == [("ethnicity = White", 8527, -5), ("race = White", 8527, -4)]
    assert data.num_rows == 2
    assert reference.column("covariate_id").to_pylist() == sorted(
        covariate_id(("Demographics", 8527, None, code, None, None)) for code in (-4, -5)
    )


def test_ids_of_sex_age_and_calendar_covariates_do_not_change_with_race_on() -> None:
    people = [(1972, 8507, 8527)]
    plain = Demographics(age="five_year_groups", index_year=True, index_month=True)
    with_race = Demographics(
        age="five_year_groups", index_year=True, index_month=True, race=True, ethnicity=True
    )
    _, before = run_analyses(tiny_cdm([0], [], people=people), [plain], CONTEXT)
    _, after = run_analyses(tiny_cdm([0], [], people=people), [with_race], CONTEXT)
    ids = set(before.column("covariate_id").to_pylist())
    assert ids <= set(after.column("covariate_id").to_pylist())
    assert len(ids) == 4


def test_sort_long_covariates_duckdb_matches_pyarrow_and_pc_filters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    part1 = pa.table(
        {
            "row_id": pa.array([2, 0, 1, 0, 0], pa.int32()),
            "covariate_id": pa.array([300, 200, 100, 200, 200], pa.int64()),
            "value": pa.array([1.0, 2.0, 3.0, 4.0, 5.0], pa.float32()),
            "day_offset": pa.array([-5, None, -1, -10, -2], pa.int32()),
        }
    )
    part2 = pa.table(
        {
            "row_id": pa.array([1, 2, 0], pa.int32()),
            "covariate_id": pa.array([50, 100, 100], pa.int64()),
            "value": pa.array([6.0, 7.0, 8.0], pa.float32()),
            "day_offset": pa.array([None, -3, None], pa.int32()),
        }
    )
    expected = covariate_sql._sort_long_covariates([part1, part2])
    monkeypatch.setattr(covariate_sql, "_SORT_DUCKDB_MIN_ROWS", 0)
    duck_sorted = covariate_sql._sort_long_covariates([part1, part2])
    assert duck_sorted.equals(expected)

    adapter = tiny_cdm([0, 10, 20], [(0, 11, -3, 0), (1, 12, -2, 0), (2, 11, -1, 0)])
    analyses: list[Any] = [Concepts(domain="condition", window=Window(-30, -1))]
    data, ref = run_analyses(adapter, analyses, CONTEXT, exclude_concepts=[12])
    assert data.equals(
        data.sort_by(
            [("row_id", "ascending"), ("covariate_id", "ascending"), ("day_offset", "ascending")]
        )
    )
    assert ref.column("concept_id").to_pylist() == [11]


def test_run_analyses_spills_to_parquet_and_cleans_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = tiny_cdm(
        [0, 10, 20],
        [(0, 11, -3, 0), (1, 12, -2, 0), (2, 11, -1, 0), (0, 11, -10, 1)],
    )
    analyses: list[Any] = [
        Demographics(age="years"),
        Concepts(domain="condition", window=Window(-30, -1)),
    ]
    data_mem, ref_mem = run_analyses(adapter, analyses, CONTEXT)

    import tempfile

    temp_dirs: list[str] = []
    real_tempdir = covariate_sql.tempfile.TemporaryDirectory

    def track_tempdir(prefix: str = "") -> tempfile.TemporaryDirectory[str]:
        d = real_tempdir(prefix=prefix)
        temp_dirs.append(d.name)
        return d

    monkeypatch.setattr(covariate_sql, "_SORT_DUCKDB_MIN_ROWS", 0)
    monkeypatch.setattr(covariate_sql.tempfile, "TemporaryDirectory", track_tempdir)
    data_spill, ref_spill = run_analyses(adapter, analyses, CONTEXT)

    from pathlib import Path

    assert len(temp_dirs) == 1
    assert not Path(temp_dirs[0]).exists()
    assert data_spill.equals(data_mem)
    assert ref_spill.equals(ref_mem)


def test_multi_window_concepts_matches_individual_queries() -> None:
    from prognos._db.covariates import COVARIATE_TAG

    adapter = tiny_cdm(
        [0, 10, 20],
        [
            (0, 12, -3, 0),
            (0, 11, -100, 0),
            (0, 12, -200, 0),
            (1, 11, -10, 0),
            (2, 13, -50, 0),
            (2, 12, -2, 0),
            (2, 13, -20, 15),
        ],
    )
    groups: list[list[Any]] = [
        # Nested windows with ancestors=True
        [
            Concepts(domain="condition", window=Window(-365, -1), ancestors=True),
            Concepts(domain="condition", window=Window(-30, -1), ancestors=True),
        ],
        # Nested windows with ancestors=False and one empty short window
        [
            Concepts(domain="condition", window=Window(-365, -1), ancestors=False),
            Concepts(domain="condition", window=Window(-1, -1), ancestors=False),
        ],
        # Unbounded + bounded with eras=True
        [
            Concepts(domain="drug", window=Window(None, -1), eras=True, ancestors=True),
            Concepts(domain="drug", window=Window(-30, -1), eras=True, ancestors=True),
        ],
        # Disjoint non-nested windows with ancestors=True
        [
            Concepts(domain="condition", window=Window(-365, -31), ancestors=True),
            Concepts(domain="condition", window=Window(-30, -1), ancestors=True),
        ],
    ]
    for grp in groups:
        for exc in ((), (12,)):
            before_group = len(adapter.statements)
            d_group, r_group = run_analyses(adapter, grp, CONTEXT, exclude_concepts=exc)
            group_cov_q = sum(
                1 for s in adapter.statements[before_group:] if s.startswith(COVARIATE_TAG)
            )
            assert group_cov_q == 1

            parts_d: list[pa.Table] = []
            parts_r: list[pa.Table] = []
            for a in grp:
                di, ri = run_analyses(adapter, [a], CONTEXT, exclude_concepts=exc)
                if di.num_rows > 0:
                    parts_d.append(di)
                if ri.num_rows > 0:
                    parts_r.append(ri)
            d_ind = (
                pa.concat_tables(parts_d).sort_by(
                    [
                        ("row_id", "ascending"),
                        ("covariate_id", "ascending"),
                        ("day_offset", "ascending"),
                    ]
                )
                if parts_d
                else d_group.slice(0, 0)
            )
            r_ind = (
                pa.concat_tables(parts_r).sort_by([("covariate_id", "ascending")])
                if parts_r
                else r_group.slice(0, 0)
            )
            assert d_group.equals(d_ind)
            assert r_group.equals(r_ind)
