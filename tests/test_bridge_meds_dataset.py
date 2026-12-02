"""Tests for cohort-scoped and full-CDM OMOP -> MEDS dataset export."""

from __future__ import annotations

import datetime
import json
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import prognos as pg
from prognos._db.dialect import dialect_for
from prognos._errors import DataError, SpecError
from prognos.bridge import meds
from prognos.bridge._meds_etl import _DOMAIN_SPECS, _death_sql, _domain_sql, _person_sql


def _assert_meds_shard_sorted(tbl: pa.Table) -> None:
    """Verify exact MEDS ordering: (subject_id ASC, time ASC NULLS FIRST, code ASC)."""
    sids = tbl.column("subject_id").to_pylist()
    times = tbl.column("time").to_pylist()
    codes = tbl.column("code").to_pylist()
    keys = [
        (sid, (0, datetime.datetime.min) if t is None else (1, t), code)
        for sid, t, code in zip(sids, times, codes, strict=True)
    ]
    assert keys == sorted(keys)


def _build_rich_omop_cdm(
    tmp_path: Path,
    *,
    include_concept: bool = True,
    include_ancestor: bool = True,
    include_death: bool = True,
) -> pg.CdmDatabase:
    db_path = tmp_path / "rich_omop.duckdb"
    con = duckdb.connect(str(db_path))
    con.execute(
        """
        CREATE TABLE cdm_source (
            cdm_source_name VARCHAR,
            cdm_version VARCHAR,
            vocabulary_version VARCHAR,
            source_release_date DATE
        );
        INSERT INTO cdm_source VALUES ('SyntheticRichCDM', 'v5.4', 'v2026', DATE '2026-01-01');

        CREATE TABLE cohort (
            cohort_definition_id INTEGER,
            subject_id BIGINT,
            cohort_start_date DATE,
            cohort_end_date DATE
        );

        CREATE TABLE observation_period (
            observation_period_id BIGINT,
            person_id BIGINT,
            observation_period_start_date DATE,
            observation_period_end_date DATE
        );
        INSERT INTO observation_period VALUES
            (1, 1, DATE '2018-01-01', DATE '2023-01-01'),
            (2, 2, DATE '2018-01-01', DATE '2023-01-01'),
            (3, 3, DATE '2018-01-01', DATE '2023-01-01');

        CREATE TABLE person (
            person_id BIGINT,
            gender_concept_id BIGINT,
            year_of_birth INTEGER,
            month_of_birth INTEGER,
            day_of_birth INTEGER,
            birth_datetime TIMESTAMP,
            race_concept_id BIGINT,
            ethnicity_concept_id BIGINT
        );
        INSERT INTO person VALUES
            (1, 8532, 1965, 3, 14, TIMESTAMP '1965-03-14 08:15:00', 8527, 38003564),
            (2, 8507, 1980, 2, 30, NULL, 0, 0),
            (3, 8532, 1955, NULL, NULL, NULL, 8516, 0);

        CREATE TABLE condition_occurrence (
            person_id BIGINT,
            condition_concept_id BIGINT,
            condition_start_date DATE,
            condition_start_datetime TIMESTAMP,
            condition_end_date DATE,
            condition_end_datetime TIMESTAMP
        );
        INSERT INTO condition_occurrence VALUES
            (1, 201826, DATE '2020-01-10',
             TIMESTAMP '2020-01-10 14:30:00', DATE '2020-01-15', NULL),
            (2, 201826, DATE '2020-02-05', NULL, DATE '2020-02-07', NULL),
            (2, 0, DATE '2020-02-06', NULL, NULL, NULL);

        CREATE TABLE measurement (
            person_id BIGINT,
            measurement_concept_id BIGINT,
            measurement_date DATE,
            measurement_datetime TIMESTAMP,
            value_as_number DOUBLE,
            value_as_concept_id BIGINT,
            unit_concept_id BIGINT,
            value_as_string VARCHAR
        );
        INSERT INTO measurement VALUES
            (1, 3004501, DATE '2020-01-11', NULL, 126.5, NULL, 8840, '126.5'),
            (1, 3004501, DATE '2020-01-12', NULL, 130.0, NULL, 0, '130'),
            (2, 3020891, DATE '2020-02-06',
             TIMESTAMP '2020-02-06 09:05:00', NULL, 45884084, 0, 'Positive');

        CREATE TABLE visit_occurrence (
            person_id BIGINT,
            visit_concept_id BIGINT,
            visit_start_date DATE,
            visit_start_datetime TIMESTAMP,
            visit_end_date DATE,
            visit_end_datetime TIMESTAMP
        );
        INSERT INTO visit_occurrence VALUES
            (1, 9201, DATE '2020-01-10', TIMESTAMP '2020-01-10 10:00:00',
             DATE '2020-01-12', TIMESTAMP '2020-01-12 16:00:00');
        """
    )
    if include_death:
        con.execute(
            """
            CREATE TABLE death (
                person_id BIGINT,
                death_date DATE,
                death_datetime TIMESTAMP
            );
            INSERT INTO death VALUES (3, DATE '2022-05-01', NULL);
            """
        )
    if include_concept:
        con.execute(
            """
            CREATE TABLE concept (
                concept_id BIGINT,
                concept_name VARCHAR,
                vocabulary_id VARCHAR,
                concept_code VARCHAR
            );
            INSERT INTO concept VALUES
                (8532, 'FEMALE', 'Gender', 'F'),
                (8507, 'MALE', 'Gender', 'M'),
                (8527, 'White', 'Race', '5'),
                (8516, 'Black or African American', 'Race', '3'),
                (38003564, 'Not Hispanic or Latino', 'Ethnicity', 'Not Hispanic'),
                (201826, 'Type 2 diabetes mellitus', 'SNOMED', '44054006'),
                (201820, 'Diabetes mellitus', 'SNOMED', '73211009'),
                (3004501, 'Glucose [Mass/volume] in Serum or Plasma', 'LOINC', '2345-7'),
                (8840, 'milligram per deciliter', 'UCUM', 'mg/dL'),
                (3020891, 'Body temperature', 'LOINC', '8310-5'),
                (45884084, 'Positive', 'LOINC', 'LA6576-8'),
                (9201, 'Inpatient Visit', 'Visit', 'IP');
            """
        )
    if include_ancestor:
        con.execute(
            """
            CREATE TABLE concept_ancestor (
                ancestor_concept_id BIGINT,
                descendant_concept_id BIGINT,
                min_levels_of_separation INTEGER,
                max_levels_of_separation INTEGER
            );
            INSERT INTO concept_ancestor VALUES
                (201820, 201826, 1, 1),
                (201826, 201826, 0, 0);
            """
        )
    con.close()
    return pg.connect(db_path, cdm_schema="main", name="rich_test")


# ---------------------------------------------------------------------------
# Rich synthetic OMOP -> MEDS feature tests
# ---------------------------------------------------------------------------


def test_export_dataset_rich_omop_conventions_and_metadata(tmp_path: Path) -> None:
    cdm = _build_rich_omop_cdm(tmp_path)
    out = tmp_path / "meds_rich"
    report = meds.export_dataset(
        cdm,
        out,
        include_end_events=True,
        include_units=True,
        include_text_values=True,
        include_parent_codes=True,
    )

    assert (out / "data" / "0.parquet").is_file()
    assert (out / "metadata" / "dataset.json").is_file()
    assert (out / "metadata" / "codes.parquet").is_file()
    assert not (out / "metadata" / "subject_splits.parquet").exists()

    # Skipped missing tables (drug_exposure, procedure_occurrence, observation, device_exposure)
    assert any("drug_exposure" in line for line in report.dropped)

    tbl = pq.read_table(out / "data" / "0.parquet")
    assert tbl.column_names == ["subject_id", "time", "code", "numeric_value", "text_value"]
    assert tbl.schema.field("subject_id").type == pa.int64()
    assert tbl.schema.field("subject_id").nullable is False
    assert tbl.schema.field("time").type == pa.timestamp("us")
    assert tbl.schema.field("time").type.tz is None
    assert tbl.schema.field("code").type == pa.string()
    assert tbl.schema.field("code").nullable is False
    assert tbl.schema.field("numeric_value").type == pa.float32()
    assert tbl.schema.field("text_value").type == pa.string()
    _assert_meds_shard_sorted(tbl)

    rows = tbl.to_pylist()
    # Subject 1: static demographics (time=None) come before MEDS_BIRTH and timed events
    s1 = [r for r in rows if r["subject_id"] == 1]
    assert s1[0]["time"] is None
    s1_codes = {r["code"] for r in s1}
    assert {"Gender/F", "Race/5", "Ethnicity/Not Hispanic", "MEDS_BIRTH"}.issubset(s1_codes)
    # Unit-qualified measurement and non-unit measurement
    assert "LOINC/2345-7//UCUM/mg/dL" in s1_codes
    assert "LOINC/2345-7" in s1_codes
    unit_row = next(r for r in s1 if r["code"] == "LOINC/2345-7//UCUM/mg/dL")
    assert unit_row["numeric_value"] == pytest.approx(126.5)
    assert unit_row["text_value"] == "126.5"
    # Preferred datetime on condition & visit, plus //END events
    cond_row = next(r for r in s1 if r["code"] == "SNOMED/44054006")
    assert cond_row["time"] == datetime.datetime(2020, 1, 10, 14, 30, 0)
    assert "SNOMED/44054006//END" in s1_codes
    assert "Visit/IP//END" in s1_codes
    visit_end = next(r for r in s1 if r["code"] == "Visit/IP//END")
    assert visit_end["time"] == datetime.datetime(2020, 1, 12, 16, 0, 0)

    # Subject 2: invalid day_of_birth (Feb 30) safely falls back to Feb 1; concept_id=0 skipped;
    # categorical measurement gets value_as_concept_id suffix
    s2 = [r for r in rows if r["subject_id"] == 2]
    s2_birth = next(r for r in s2 if r["code"] == "MEDS_BIRTH")
    assert s2_birth["time"] == datetime.datetime(1980, 2, 1, 0, 0, 0)
    assert any(r["code"] == "LOINC/8310-5//LOINC/LA6576-8" for r in s2)
    assert not any("OMOP/0" in r["code"] for r in s2)

    # Subject 3: MEDS_DEATH emitted
    s3 = [r for r in rows if r["subject_id"] == 3]
    s3_death = next(r for r in s3 if r["code"] == "MEDS_DEATH")
    assert s3_death["time"] == datetime.datetime(2022, 5, 1, 0, 0, 0)

    # metadata/dataset.json
    ds_meta = json.loads((out / "metadata" / "dataset.json").read_text(encoding="utf-8"))
    assert ds_meta["dataset_name"] == "SyntheticRichCDM"
    assert ds_meta["etl_name"] == "prognos.bridge.meds"
    assert ds_meta["extension_columns"] == ["text_value"]
    assert ds_meta["site_properties"]["code_format"] == "vocabulary"

    # metadata/codes.parquet: every data code is present + direct concept_ancestor parents!
    codes_tbl = pq.read_table(out / "metadata" / "codes.parquet")
    assert codes_tbl.column_names == ["code", "description", "parent_codes"]
    code_map = {r["code"]: (r["description"], r["parent_codes"]) for r in codes_tbl.to_pylist()}
    data_codes = set(tbl.column("code").to_pylist())
    assert data_codes.issubset(code_map.keys())
    assert code_map["SNOMED/44054006"][0] == "Type 2 diabetes mellitus"
    assert code_map["SNOMED/44054006"][1] == ["SNOMED/73211009"]
    assert code_map["LOINC/2345-7//UCUM/mg/dL"][1] == ["LOINC/2345-7"]
    assert code_map["SNOMED/44054006//END"][1] == ["SNOMED/44054006"]
    cdm.close()


def test_export_dataset_concept_id_format_and_missing_optional_tables(tmp_path: Path) -> None:
    cdm = _build_rich_omop_cdm(
        tmp_path, include_concept=False, include_ancestor=False, include_death=False
    )
    out = tmp_path / "meds_minimal"
    report = meds.export_dataset(
        cdm,
        out,
        source=[1, 2],
        default_split="held_out",
        code_format="concept_id",
        use_datetimes=False,
        date_time_of_day=datetime.time(12, 0, 0),
        include_units=False,
    )
    assert any("concept table not found" in line for line in report.dropped)
    assert any("concept_ancestor" in line for line in report.dropped)
    assert any("death table not found" in line for line in report.dropped)

    tbl = pq.read_table(out / "data" / "held_out" / "0.parquet")
    assert tbl.column_names == ["subject_id", "time", "code", "numeric_value"]
    assert set(tbl.column("subject_id").to_pylist()) == {1, 2}
    codes = set(tbl.column("code").to_pylist())
    assert "OMOP/201826" in codes
    assert "OMOP/3004501" in codes
    assert "MEDS_BIRTH" in codes
    # use_datetimes=False uses date + date_time_of_day (12:00:00)
    cond1 = next(r for r in tbl.to_pylist() if r["subject_id"] == 1 and r["code"] == "OMOP/201826")
    assert cond1["time"] == datetime.datetime(2020, 1, 10, 12, 0, 0)

    splits = pq.read_table(out / "metadata" / "subject_splits.parquet")
    assert splits.to_pydict() == {"subject_id": [1, 2], "split": ["held_out", "held_out"]}
    cdm.close()


# ---------------------------------------------------------------------------
# Eunomia whole-CDM and cohort-scoped paired MEDS + labels tests
# ---------------------------------------------------------------------------


def test_export_dataset_eunomia_whole_cdm_sharded(tmp_path: Path) -> None:
    cdm = pg.eunomia()
    out = tmp_path / "eunomia_meds"
    report = meds.export_dataset(
        cdm,
        out,
        n_shards=4,
        domains=("condition", "drug", "visit"),
    )
    assert report.transferred
    shard_files = sorted((out / "data").glob("*.parquet"))
    assert len(shard_files) == 4

    seen_subjects: set[int] = set()
    all_codes: set[str] = set()
    total_events = 0
    for f in shard_files:
        tbl = pq.read_table(f)
        _assert_meds_shard_sorted(tbl)
        total_events += tbl.num_rows
        sids = set(tbl.column("subject_id").to_pylist())
        assert seen_subjects.isdisjoint(sids), "subject_id split across shards!"
        seen_subjects.update(sids)
        all_codes.update(tbl.column("code").to_pylist())

    assert len(seen_subjects) > 2_000
    assert total_events > 10_000
    assert "MEDS_BIRTH" in all_codes

    codes_tbl = pq.read_table(out / "metadata" / "codes.parquet")
    assert all_codes.issubset(set(codes_tbl.column("code").to_pylist()))
    # Eunomia has concept_ancestor populated -> parent_codes should have non-null entries
    non_null_parents = sum(p is not None for p in codes_tbl.column("parent_codes").to_pylist())
    assert non_null_parents > 0


def test_export_dataset_eunomia_cohort_scoped_with_labels_and_roundtrip(tmp_path: Path) -> None:
    cdm = pg.eunomia()
    problem = pg.Problem(
        target=pg.Cohort(1, name="Celecoxib"),
        outcome=pg.Cohort(3, name="GI bleed"),
        time_at_risk=pg.TimeAtRisk(1, 365),
    )
    pop_data = meds.extract_population(problem, cdm)
    part = pg.split(pop_data, pg.Split(test_fraction=0.25, folds=3), seed=42)

    meds_dir = tmp_path / "meds_study"
    labels_dir = tmp_path / "meds_labels"
    report = meds.export_dataset(
        cdm,
        meds_dir,
        source=pop_data,
        partition=part,
        domains=("condition", "drug", "measurement", "visit"),
        shard_size=300,
        labels_dir=labels_dir,
    )
    assert report.transferred

    # Every data shard has a 1-to-1 mirrored label shard with identical split layout
    data_shards = sorted(
        p.relative_to(meds_dir / "data") for p in (meds_dir / "data").rglob("*.parquet")
    )
    label_shards = sorted(p.relative_to(labels_dir) for p in labels_dir.rglob("*.parquet"))
    assert data_shards == label_shards
    assert any(p.parts[0] == "train" for p in data_shards)
    assert any(p.parts[0] == "tuning" for p in data_shards)
    assert any(p.parts[0] == "held_out" for p in data_shards)
    assert len(data_shards) >= 4  # shard_size=300 splits train across multiple shards

    # Verify cohort scoping: only cohort subjects exported (strictly fewer than full Eunomia)
    splits_tbl = pq.read_table(meds_dir / "metadata" / "subject_splits.parquet")
    cohort_subjects = set(pop_data.population.column("person_id").to_pylist())
    assert set(splits_tbl.column("subject_id").to_pylist()) == cohort_subjects

    # Verify strict day-0 anti-leakage alignment between data events and labels:
    # For every held_out label, its prediction_time is (index_date - 1d) 23:59:59.999999,
    # strictly before any DATE-only event at index_date 00:00:00!
    index_by_person = dict(
        zip(
            pop_data.population.column("person_id").to_pylist(),
            pop_data.population.column("index_date").to_pylist(),
            strict=True,
        )
    )
    preds_dir = tmp_path / "mock_preds"
    rng = np.random.default_rng(5)
    for rel in label_shards:
        if rel.parts[0] != "held_out":
            continue
        lbl = pq.read_table(labels_dir / rel)
        dat = pq.read_table(meds_dir / "data" / rel)
        _assert_meds_shard_sorted(dat)
        assert set(lbl.column("subject_id").to_pylist()).issubset(
            set(dat.column("subject_id").to_pylist())
        )
        for sid, ptime in zip(
            lbl.column("subject_id").to_pylist(),
            lbl.column("prediction_time").to_pylist(),
            strict=True,
        ):
            idx_dt = datetime.datetime.combine(index_by_person[sid], datetime.time(0, 0, 0))
            assert ptime < idx_dt
        probs = np.clip(
            0.15
            + 0.35 * lbl.column("boolean_value").to_numpy().astype(float)
            + rng.normal(0.0, 0.1, lbl.num_rows),
            0.01,
            0.99,
        )
        dst = preds_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(
            pa.table(
                {
                    "subject_id": lbl.column("subject_id"),
                    "prediction_time": lbl.column("prediction_time"),
                    "boolean_value": lbl.column("boolean_value"),
                    "predicted_boolean_probability": pa.array(probs, pa.float64()),
                }
            ),
            dst,
        )

    # Round-trip import_predictions -> evaluate -> standalone HTML report
    imported, _ = meds.import_predictions(preds_dir, pop_data, rows=part.test)
    assert imported.to_arrow().num_rows == part.test.size
    ev = pg.evaluate(imported, bootstrap_samples=0)
    assert ev.metric("auroc").value is not None and ev.metric("auroc").value > 0.7


# ---------------------------------------------------------------------------
# Multi-dialect SQL generation & validation tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dialect_name", ["duckdb", "postgresql", "sqlserver", "databricks"])
def test_meds_etl_sql_renders_cleanly_across_all_dialects(dialect_name: str) -> None:
    d = dialect_for(dialect_name)
    scope = d.temp_table_ref("prognos_meds_shard_persons", work_schema="work")
    p_sql = _person_sql(
        d,
        "cdm",
        {"person_id", "gender_concept_id", "year_of_birth", "birth_datetime"},
        scope,
    )
    assert "INNER JOIN" in p_sql and "person" in p_sql

    d_sql = _death_sql(d, "cdm", {"person_id", "death_date"}, scope)
    assert "NULL AS death_datetime" in d_sql

    m_sql = _domain_sql(
        d,
        "cdm",
        _DOMAIN_SPECS["measurement"],
        {
            "person_id",
            "measurement_concept_id",
            "measurement_date",
            "value_as_number",
            "unit_concept_id",
        },
        scope,
        use_datetimes=True,
        include_end_events=False,
        include_units=True,
        include_text_values=True,
    )
    assert "measurement_concept_id <> 0" in m_sql
    assert "NULL AS start_dt" in m_sql
    assert "NULL AS value_as_string" in m_sql


def test_export_dataset_argument_validation(tmp_path: Path) -> None:
    cdm = pg.eunomia()
    file_path = tmp_path / "existing.txt"
    file_path.write_text("x", encoding="utf-8")

    with pytest.raises(DataError, match="existing file"):
        meds.export_dataset(cdm, file_path)
    with pytest.raises(SpecError, match="domains"):
        meds.export_dataset(cdm, tmp_path / "d1", domains="condition")  # type: ignore[arg-type]
    with pytest.raises(SpecError, match="Unknown OMOP domain"):
        meds.export_dataset(cdm, tmp_path / "d2", domains=("bogus",))  # type: ignore[arg-type]
    with pytest.raises(SpecError, match="Nothing selected"):
        meds.export_dataset(
            cdm, tmp_path / "d3", domains=(), include_static=False, include_death=False
        )
    with pytest.raises(SpecError, match="code_format"):
        meds.export_dataset(cdm, tmp_path / "d4", code_format="icd10")  # type: ignore[arg-type]
    with pytest.raises(SpecError, match="timezone-naive"):
        meds.export_dataset(
            cdm,
            tmp_path / "d5",
            date_time_of_day=datetime.time(0, 0, tzinfo=datetime.UTC),
        )
    with pytest.raises(SpecError, match="labels_dir requires source"):
        meds.export_dataset(cdm, tmp_path / "d6", labels_dir=tmp_path / "lbl")
    with pytest.raises(SpecError, match="shard_size"):
        meds.export_dataset(cdm, tmp_path / "d7", shard_size=0)
    with pytest.raises(SpecError, match="n_shards"):
        meds.export_dataset(cdm, tmp_path / "d8", n_shards=0)
