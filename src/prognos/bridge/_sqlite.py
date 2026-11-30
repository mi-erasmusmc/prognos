"""Export prognos results to an R PatientLevelPrediction 6.7.0 SQLite database.

Writes all 31 data tables plus ``package_version`` and ``migration`` with foreign keys
enabled (fixing the upstream ``models_designs`` typo on ``performances`` so
``PRAGMA foreign_key_check`` passes cleanly). Enforces strict ``min_cell_count``
suppression across every count-bearing table and never leaks host filesystem paths.
"""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import numpy as np

from prognos._analysis import DevelopmentResult, StudyResult
from prognos._codec import encode
from prognos._data import Attrition
from prognos._diagnostics import Diagnostics
from prognos._errors import DataError, SpecError, message
from prognos._evaluation import Evaluation
from prognos._export import (
    check_minimum,
    shareable_development,
    shareable_validation,
    suppress_attrition,
)
from prognos._model import Model, Predictions
from prognos._problem import Cohort, Problem, TimeAtRisk
from prognos._provenance import DataSource
from prognos._validation import Recalibration, ValidationResult

__all__ = ["export_results_sqlite", "normalize_table_prefix"]

PLP_VERSION = "6.7.0"
_MIGRATIONS: tuple[tuple[str, int], ...] = (
    ("Migration_1-store_version.sql", 1),
    ("Migration_2-add_hyperparameter_settings.sql", 2),
    ("Migration_3-add_model_name.sql", 3),
)

_PREFIX_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")

_EVAL_LABELS: dict[str, str] = {
    "train": "Train",
    "test": "Test",
    "cv": "CV",
    "validation": "Validation",
}

_BINARY_METRIC_MAP: dict[str, str] = {
    "auroc": "AUROC",
    "auprc": "AUPRC",
    "brier": "brier score",
    "brier_scaled": "brier score scaled",
    "calibration_in_the_large": "calibrationInLarge intercept",
    "calibration_slope": "weakCalibration.calibrationSlope",
    "ici": "Eavg",
    "e90": "E90",
    "emax": "Emax",
}

_SURVIVAL_METRIC_MAP: dict[str, str] = {
    "c_index": "C-statistic",
}


def normalize_table_prefix(table_prefix: str) -> str:
    """Validate and normalise ``table_prefix`` to lowercase with a single trailing underscore.

    An empty string ``""`` is accepted (unprefixed tables, as in PLP's ``viewPlp``).

    Raises:
        SpecError: If ``table_prefix`` is not a string or contains invalid characters.
    """
    if not isinstance(table_prefix, str):
        raise SpecError(
            message(
                "table_prefix must be a string.",
                "It prefixes every SQLite table name in the PLP results database.",
                "Pass a prefix such as 'plp_' or '' for unprefixed tables.",
                table_prefix,
            )
        )
    raw = table_prefix.strip()
    if raw == "":
        return ""
    if not _PREFIX_RE.fullmatch(raw):
        raise SpecError(
            message(
                f"Invalid table_prefix {table_prefix!r}.",
                "A SQLite table prefix must start with a letter and contain only letters, "
                "digits and underscores.",
                "Pass a valid identifier prefix such as 'plp_' or ''.",
                table_prefix,
            )
        )
    stripped = raw.rstrip("_").lower()
    if not stripped:
        raise SpecError(
            message(
                f"Invalid table_prefix {table_prefix!r}.",
                "A prefix cannot consist only of underscores.",
                "Pass a prefix such as 'plp_' or ''.",
                table_prefix,
            )
        )
    if stripped == "sqlite" or stripped.startswith("sqlite_"):
        raise SpecError(
            message(
                f"Invalid table_prefix {table_prefix!r}: "
                "SQLite reserves names starting with 'sqlite_'.",
                "Creating tables whose name begins with sqlite_ fails with a SQLite error.",
                "Pass a different prefix such as 'plp_' or ''.",
                table_prefix,
            )
        )
    return f"{stripped}_"


def _ddl_statements(p: str) -> tuple[str, ...]:
    """Return the PLP 6.7.0 SQLite DDL (31 data tables + package_version + migration)."""
    return (
        f"""CREATE TABLE {p}cohorts (
            cohort_id INTEGER PRIMARY KEY AUTOINCREMENT,
            cohort_definition_id INT NOT NULL,
            cohort_name TEXT NOT NULL
        )""",
        f"""CREATE TABLE {p}cohort_definition (
            cohort_definition_id INT NOT NULL,
            cohort_name TEXT NOT NULL,
            description TEXT,
            json TEXT,
            sql_command TEXT
        )""",
        f"""CREATE TABLE {p}database_meta_data (
            database_id TEXT PRIMARY KEY,
            cdm_source_name TEXT NOT NULL,
            cdm_source_abbreviation TEXT NOT NULL,
            cdm_holder TEXT,
            source_description TEXT,
            source_documentation_reference TEXT,
            cdm_etl_reference TEXT,
            source_release_date TEXT,
            cdm_release_date TEXT,
            cdm_version TEXT,
            vocabulary_version TEXT,
            max_obs_period_end_date TEXT
        )""",
        f"""CREATE TABLE {p}database_details (
            database_id INTEGER PRIMARY KEY AUTOINCREMENT,
            database_meta_data_id TEXT,
            FOREIGN KEY (database_meta_data_id) REFERENCES {p}database_meta_data(database_id)
        )""",
        f"""CREATE TABLE {p}tars (
            tar_id INTEGER PRIMARY KEY AUTOINCREMENT,
            tar_start_day INT NOT NULL,
            tar_start_anchor VARCHAR(20) NOT NULL,
            tar_end_day INT NOT NULL,
            tar_end_anchor VARCHAR(20) NOT NULL
        )""",
        f"""CREATE TABLE {p}population_settings (
            population_setting_id INTEGER PRIMARY KEY AUTOINCREMENT,
            population_settings_json TEXT NOT NULL
        )""",
        f"""CREATE TABLE {p}covariate_settings (
            covariate_setting_id INTEGER PRIMARY KEY AUTOINCREMENT,
            covariate_settings_json TEXT NOT NULL
        )""",
        f"""CREATE TABLE {p}model_settings (
            model_setting_id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_type VARCHAR(50),
            model_settings_json TEXT,
            model_name VARCHAR(255)
        )""",
        f"""CREATE TABLE {p}split_settings (
            split_setting_id INTEGER PRIMARY KEY AUTOINCREMENT,
            split_settings_json TEXT
        )""",
        f"""CREATE TABLE {p}plp_data_settings (
            plp_data_setting_id INTEGER PRIMARY KEY AUTOINCREMENT,
            plp_data_settings_json TEXT
        )""",
        f"""CREATE TABLE {p}feature_engineering_settings (
            feature_engineering_setting_id INTEGER PRIMARY KEY AUTOINCREMENT,
            feature_engineering_settings_json TEXT
        )""",
        f"""CREATE TABLE {p}tidy_covariates_settings (
            tidy_covariates_setting_id INTEGER PRIMARY KEY AUTOINCREMENT,
            tidy_covariates_settings_json TEXT
        )""",
        f"""CREATE TABLE {p}sample_settings (
            sample_setting_id INTEGER PRIMARY KEY AUTOINCREMENT,
            sample_settings_json TEXT
        )""",
        f"""CREATE TABLE {p}hyperparameter_settings (
            hyperparameter_setting_id INTEGER PRIMARY KEY AUTOINCREMENT,
            hyperparameter_settings_json TEXT NOT NULL
        )""",
        f"""CREATE TABLE {p}model_designs (
            model_design_id INTEGER PRIMARY KEY AUTOINCREMENT,
            target_id INT NOT NULL,
            outcome_id INT NOT NULL,
            tar_id INT NOT NULL,
            plp_data_setting_id INT NOT NULL,
            population_setting_id INT NOT NULL,
            model_setting_id INT NOT NULL,
            covariate_setting_id INT NOT NULL,
            sample_setting_id INT NOT NULL,
            split_setting_id INT NOT NULL,
            feature_engineering_setting_id INT NOT NULL,
            tidy_covariates_setting_id INT NOT NULL,
            hyperparameter_setting_id INT,
            FOREIGN KEY (target_id) REFERENCES {p}cohorts(cohort_id),
            FOREIGN KEY (outcome_id) REFERENCES {p}cohorts(cohort_id),
            FOREIGN KEY (tar_id) REFERENCES {p}tars(tar_id),
            FOREIGN KEY (population_setting_id)
                REFERENCES {p}population_settings(population_setting_id),
            FOREIGN KEY (model_setting_id)
                REFERENCES {p}model_settings(model_setting_id),
            FOREIGN KEY (covariate_setting_id)
                REFERENCES {p}covariate_settings(covariate_setting_id),
            FOREIGN KEY (sample_setting_id)
                REFERENCES {p}sample_settings(sample_setting_id),
            FOREIGN KEY (split_setting_id)
                REFERENCES {p}split_settings(split_setting_id),
            FOREIGN KEY (plp_data_setting_id)
                REFERENCES {p}plp_data_settings(plp_data_setting_id),
            FOREIGN KEY (feature_engineering_setting_id)
                REFERENCES {p}feature_engineering_settings(feature_engineering_setting_id),
            FOREIGN KEY (tidy_covariates_setting_id)
                REFERENCES {p}tidy_covariates_settings(tidy_covariates_setting_id),
            FOREIGN KEY (hyperparameter_setting_id)
                REFERENCES {p}hyperparameter_settings(hyperparameter_setting_id)
        )""",
        f"""CREATE TABLE {p}diagnostics (
            diagnostic_id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_design_id INT,
            database_id INT NOT NULL,
            execution_date_time VARCHAR(100),
            FOREIGN KEY (model_design_id) REFERENCES {p}model_designs(model_design_id),
            FOREIGN KEY (database_id) REFERENCES {p}database_details(database_id)
        )""",
        f"""CREATE TABLE {p}diagnostic_summary (
            diagnostic_id INT NOT NULL,
            probast_id VARCHAR(50),
            result_value VARCHAR(50),
            FOREIGN KEY (diagnostic_id) REFERENCES {p}diagnostics(diagnostic_id)
        )""",
        f"""CREATE TABLE {p}diagnostic_predictors (
            diagnostic_id INT NOT NULL,
            days_to_event INT,
            outcome_at_time INT,
            observed_at_start_of_day BIGINT,
            probast_id VARCHAR(50),
            input_type VARCHAR(50),
            FOREIGN KEY (diagnostic_id) REFERENCES {p}diagnostics(diagnostic_id)
        )""",
        f"""CREATE TABLE {p}diagnostic_participants (
            diagnostic_id INT NOT NULL,
            design VARCHAR(50),
            metric VARCHAR(50),
            value REAL,
            probast_id VARCHAR(50),
            FOREIGN KEY (diagnostic_id) REFERENCES {p}diagnostics(diagnostic_id)
        )""",
        f"""CREATE TABLE {p}diagnostic_outcomes (
            diagnostic_id INT NOT NULL,
            xvalue INT,
            outcome_percent REAL,
            aggregation VARCHAR(50),
            probast_id VARCHAR(50),
            input_type VARCHAR(50),
            FOREIGN KEY (diagnostic_id) REFERENCES {p}diagnostics(diagnostic_id)
        )""",
        f"""CREATE TABLE {p}diagnostic_designs (
            diagnostic_id INT NOT NULL,
            probast_id VARCHAR(50),
            value VARCHAR(50),
            FOREIGN KEY (diagnostic_id) REFERENCES {p}diagnostics(diagnostic_id)
        )""",
        f"""CREATE TABLE {p}models (
            model_id INTEGER PRIMARY KEY AUTOINCREMENT,
            analysis_id VARCHAR(50),
            model_design_id INT,
            database_id INT NOT NULL,
            model_type VARCHAR(50),
            plp_model_file TEXT NOT NULL,
            train_details TEXT,
            preprocessing TEXT,
            execution_date_time VARCHAR(100),
            training_time VARCHAR(100),
            intercept REAL,
            FOREIGN KEY (model_design_id) REFERENCES {p}model_designs(model_design_id),
            FOREIGN KEY (database_id) REFERENCES {p}database_details(database_id)
        )""",
        f"""CREATE TABLE {p}recalibrations (
            recalibration_id INTEGER PRIMARY KEY AUTOINCREMENT,
            original_model_id INT NOT NULL,
            recalibrated_model_id INT NOT NULL,
            recalibration_type VARCHAR(15),
            recalibration_json TEXT,
            FOREIGN KEY (original_model_id) REFERENCES {p}models(model_id),
            FOREIGN KEY (recalibrated_model_id) REFERENCES {p}models(model_id)
        )""",
        f"""CREATE TABLE {p}performances (
            performance_id INTEGER PRIMARY KEY AUTOINCREMENT,
            model_design_id INT NOT NULL,
            development_database_id INT NOT NULL,
            validation_database_id INT NOT NULL,
            target_id INT NOT NULL,
            outcome_id INT NOT NULL,
            tar_id INT NOT NULL,
            plp_data_setting_id INT NOT NULL,
            population_setting_id INT NOT NULL,
            model_development INT NOT NULL,
            execution_date_time VARCHAR(100),
            plp_version CHAR(10),
            FOREIGN KEY (model_design_id) REFERENCES {p}model_designs(model_design_id),
            FOREIGN KEY (development_database_id) REFERENCES {p}database_details(database_id),
            FOREIGN KEY (validation_database_id) REFERENCES {p}database_details(database_id),
            FOREIGN KEY (target_id) REFERENCES {p}cohorts(cohort_id),
            FOREIGN KEY (outcome_id) REFERENCES {p}cohorts(cohort_id),
            FOREIGN KEY (tar_id) REFERENCES {p}tars(tar_id),
            FOREIGN KEY (plp_data_setting_id)
                REFERENCES {p}plp_data_settings(plp_data_setting_id),
            FOREIGN KEY (population_setting_id)
                REFERENCES {p}population_settings(population_setting_id)
        )""",
        f"""CREATE TABLE {p}attrition (
            performance_id INT NOT NULL,
            outcome_id INT,
            description VARCHAR(1000),
            target_count INT,
            unique_people INT,
            outcomes INT,
            FOREIGN KEY (performance_id) REFERENCES {p}performances(performance_id)
        )""",
        f"""CREATE TABLE {p}prediction_distribution (
            performance_id INT NOT NULL,
            evaluation VARCHAR(10),
            class_label INT,
            person_count INT,
            average_predicted_probability REAL,
            st_dev_predicted_probability REAL,
            min_predicted_probability REAL,
            p_05_predicted_probability REAL,
            p_25_predicted_probability REAL,
            median_predicted_probability REAL,
            p_75_predicted_probability REAL,
            p_95_predicted_probability REAL,
            max_predicted_probability REAL,
            FOREIGN KEY (performance_id) REFERENCES {p}performances(performance_id)
        )""",
        f"""CREATE TABLE {p}covariate_summary (
            performance_id INT NOT NULL,
            covariate_id BIGINT NOT NULL,
            covariate_name VARCHAR(1000) NOT NULL,
            concept_id INT NOT NULL,
            covariate_value REAL NOT NULL,
            covariate_count INT,
            covariate_mean REAL,
            covariate_st_dev REAL,
            with_no_outcome_covariate_count INT,
            with_no_outcome_covariate_mean REAL,
            with_no_outcome_covariate_st_dev REAL,
            with_outcome_covariate_count INT,
            with_outcome_covariate_mean REAL,
            with_outcome_covariate_st_dev REAL,
            standardized_mean_diff REAL,
            FOREIGN KEY (performance_id) REFERENCES {p}performances(performance_id)
        )""",
        f"""CREATE TABLE {p}threshold_summary (
            performance_id INT NOT NULL,
            evaluation VARCHAR(10),
            prediction_threshold REAL,
            preference_threshold REAL,
            positive_count INT,
            negative_count INT,
            true_count INT,
            false_count INT,
            true_positive_count INT,
            true_negative_count INT,
            false_positive_count INT,
            false_negative_count INT,
            f_1_score REAL,
            accuracy REAL,
            sensitivity REAL,
            false_negative_rate REAL,
            false_positive_rate REAL,
            specificity REAL,
            positive_predictive_value REAL,
            false_discovery_rate REAL,
            negative_predictive_value REAL,
            false_omission_rate REAL,
            positive_likelihood_ratio REAL,
            negative_likelihood_ratio REAL,
            diagnostic_odds_ratio REAL,
            FOREIGN KEY (performance_id) REFERENCES {p}performances(performance_id)
        )""",
        f"""CREATE TABLE {p}calibration_summary (
            performance_id INT NOT NULL,
            evaluation VARCHAR(10),
            prediction_threshold REAL,
            person_count_at_risk INT,
            person_count_with_outcome INT,
            average_predicted_probability REAL,
            st_dev_predicted_probability REAL,
            min_predicted_probability REAL,
            p_25_predicted_probability REAL,
            median_predicted_probability REAL,
            p_75_predicted_probability REAL,
            max_predicted_probability REAL,
            observed_incidence REAL,
            FOREIGN KEY (performance_id) REFERENCES {p}performances(performance_id)
        )""",
        f"""CREATE TABLE {p}evaluation_statistics (
            performance_id INT NOT NULL,
            evaluation VARCHAR(10),
            metric VARCHAR(50),
            value REAL,
            FOREIGN KEY (performance_id) REFERENCES {p}performances(performance_id)
        )""",
        f"""CREATE TABLE {p}demographic_summary (
            performance_id INT NOT NULL,
            evaluation VARCHAR(10),
            age_group VARCHAR(20),
            gen_group VARCHAR(20),
            person_count_at_risk INT,
            person_count_with_outcome INT,
            average_predicted_probability REAL,
            st_dev_predicted_probability REAL,
            min_predicted_probability REAL,
            p_25_predicted_probability REAL,
            p_50_predicted_probability REAL,
            p_75_predicted_probability REAL,
            max_predicted_probability REAL,
            FOREIGN KEY (performance_id) REFERENCES {p}performances(performance_id)
        )""",
        f"""CREATE TABLE {p}package_version (
            version_number VARCHAR(50) PRIMARY KEY
        )""",
        f"""CREATE TABLE {p}migration (
            migration_file VARCHAR PRIMARY KEY,
            migration_order INT NOT NULL UNIQUE
        )""",
    )


def _canonical_json(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _finite(val: object) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int | float):
        f = float(val)
        return f if math.isfinite(f) else None
    return None


def _is_small(count: int | None, minimum: int) -> bool:
    if minimum <= 1 or count is None:
        return False
    return 0 < count < minimum


def _count_ok(count: int | None, minimum: int) -> bool:
    return count is not None and not _is_small(count, minimum)


def _pair_ok(n: int | None, events: int | None, minimum: int) -> bool:
    if n is None or events is None:
        return False
    if minimum <= 1:
        return True
    return (
        not _is_small(n, minimum)
        and not _is_small(events, minimum)
        and not _is_small(n - events, minimum)
    )


def _anchor_text(anchor: str) -> str:
    return "cohort end" if anchor == "cohort_end" else "cohort start"


def _cohort_def_id(cohort: Cohort) -> int:
    return int(cohort.id) if cohort.id is not None else 0


def _cohort_name(cohort: Cohort) -> str:
    if cohort.name:
        return cohort.name
    return f"Cohort: {_cohort_def_id(cohort)}"


class _PlpWriter:
    """Stateful writer that interns reference entities and populates PLP SQLite tables."""

    def __init__(self, conn: sqlite3.Connection, prefix: str, min_cell_count: int) -> None:
        self.conn = conn
        self.p = prefix
        self.min_cell = min_cell_count
        self._cohorts: dict[tuple[int, str], int] = {}
        self._cohort_defs: set[tuple[int, str]] = set()
        self._databases: dict[str, int] = {}
        self._tars: dict[tuple[int, str, int, str], int] = {}
        self._settings: dict[tuple[str, str], int] = {}
        self._model_settings: dict[tuple[str, str, str], int] = {}
        self._designs: dict[tuple[int, ...], int] = {}
        self._developed_designs: dict[tuple[str, str, str, str, str], int] = {}
        self._dev_design_params: dict[
            tuple[str, str, str, str, str], tuple[object, object, int | None]
        ] = {}
        self._models: dict[tuple[int, int], int] = {}
        self.transferred: list[str] = []
        self.dropped: list[str] = []

    def _model_design_key(self, model: Model) -> tuple[str, str, str, str, str]:
        return (
            model.provenance.spec_hash,
            _canonical_json(encode(model.problem)),
            _canonical_json(encode(model.covariates)),
            _canonical_json(encode(model.estimator)),
            _canonical_json([encode(step) for step in model.preprocessing]),
        )

    def register_development_design(self, result: DevelopmentResult) -> None:
        self._dev_design_params[self._model_design_key(result.model)] = (
            result.analysis.split,
            result.analysis.tuning,
            result.analysis.max_persons,
        )

    def _note_dropped(self, text: str) -> None:
        if text not in self.dropped:
            self.dropped.append(text)

    def init_schema(self) -> None:
        cur = self.conn.cursor()
        cur.execute("PRAGMA foreign_keys = ON")
        for stmt in _ddl_statements(self.p):
            cur.execute(stmt)
        cur.execute(
            f"INSERT INTO {self.p}package_version (version_number) VALUES (?)",
            (PLP_VERSION,),
        )
        cur.executemany(
            f"INSERT INTO {self.p}migration (migration_file, migration_order) VALUES (?, ?)",
            _MIGRATIONS,
        )

    def intern_cohort(self, cohort: Cohort) -> int:
        def_id = _cohort_def_id(cohort)
        name = _cohort_name(cohort)
        key = (def_id, name)
        if key in self._cohorts:
            return self._cohorts[key]
        cur = self.conn.cursor()
        if key not in self._cohort_defs:
            cur.execute(
                f"INSERT INTO {self.p}cohort_definition "
                "(cohort_definition_id, cohort_name, description, json, sql_command) "
                "VALUES (?, ?, ?, ?, ?)",
                (def_id, name, None, cohort.definition or "{}", None),
            )
            self._cohort_defs.add(key)
        cur.execute(
            f"INSERT INTO {self.p}cohorts (cohort_definition_id, cohort_name) VALUES (?, ?)",
            (def_id, name),
        )
        row_id = int(cur.lastrowid or 0)
        self._cohorts[key] = row_id
        return row_id

    def intern_database(self, source: DataSource | None) -> int:
        db_name = (
            (source.cdm_source_name or source.name) if source is not None else "unknown"
        ) or "unknown"
        if db_name in self._databases:
            return self._databases[db_name]
        cur = self.conn.cursor()
        release_date = (
            source.source_release_date.isoformat()
            if source is not None and source.source_release_date is not None
            else None
        )
        cur.execute(
            f"INSERT INTO {self.p}database_meta_data ("
            "database_id, cdm_source_name, cdm_source_abbreviation, cdm_version, "
            "vocabulary_version, source_release_date, cdm_release_date) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                db_name,
                db_name,
                db_name[:20],
                source.cdm_version if source is not None else None,
                source.vocabulary_version if source is not None else None,
                release_date,
                release_date,
            ),
        )
        cur.execute(
            f"INSERT INTO {self.p}database_details (database_meta_data_id) VALUES (?)",
            (db_name,),
        )
        row_id = int(cur.lastrowid or 0)
        self._databases[db_name] = row_id
        return row_id

    def intern_tar(self, tar: TimeAtRisk) -> int:
        key = (
            int(tar.start),
            _anchor_text(tar.start_anchor),
            int(tar.end),
            _anchor_text(tar.end_anchor),
        )
        if key in self._tars:
            return self._tars[key]
        cur = self.conn.cursor()
        cur.execute(
            f"INSERT INTO {self.p}tars "
            "(tar_start_day, tar_start_anchor, tar_end_day, tar_end_anchor) "
            "VALUES (?, ?, ?, ?)",
            key,
        )
        row_id = int(cur.lastrowid or 0)
        self._tars[key] = row_id
        return row_id

    def intern_json_setting(self, table: str, col: str, payload: object) -> int:
        text = _canonical_json(payload)
        key = (table, text)
        if key in self._settings:
            return self._settings[key]
        cur = self.conn.cursor()
        cur.execute(f"INSERT INTO {self.p}{table} ({col}) VALUES (?)", (text,))
        row_id = int(cur.lastrowid or 0)
        self._settings[key] = row_id
        return row_id

    def intern_model_setting(self, model_type: str, model_name: str, payload: object) -> int:
        text = _canonical_json(payload)
        key = (model_type, model_name, text)
        if key in self._model_settings:
            return self._model_settings[key]
        cur = self.conn.cursor()
        cur.execute(
            f"INSERT INTO {self.p}model_settings "
            "(model_type, model_settings_json, model_name) VALUES (?, ?, ?)",
            (model_type, text, model_name),
        )
        row_id = int(cur.lastrowid or 0)
        self._model_settings[key] = row_id
        return row_id

    def intern_design(
        self,
        model: Model,
        *,
        split_obj: object = None,
        tuning_obj: object = None,
        sample_size: int | None = None,
    ) -> tuple[int, int, int, int, int, int]:
        problem = model.problem
        target_id = self.intern_cohort(problem.target)
        outcome_id = self.intern_cohort(problem.outcome)
        tar_id = self.intern_tar(problem.time_at_risk)
        plp_data_id = self.intern_json_setting(
            "plp_data_settings",
            "plp_data_settings_json",
            {
                "firstExposureOnly": problem.first_entry_only,
                "washoutPeriod": problem.min_prior_observation,
                "sampleSize": sample_size,
            },
        )
        pop_id = self.intern_json_setting(
            "population_settings",
            "population_settings_json",
            _population_settings_dict(problem, binary=model.outcome_type == "binary"),
        )
        cov_id = self.intern_json_setting(
            "covariate_settings",
            "covariate_settings_json",
            encode(model.covariates),
        )
        est_name = type(model.estimator).__name__
        model_setting_id = self.intern_model_setting(
            model.outcome_type,
            est_name,
            encode(model.estimator),
        )
        sample_id = self.intern_json_setting(
            "sample_settings", "sample_settings_json", {"attr_fun": "sameData"}
        )
        split_id = self.intern_json_setting(
            "split_settings",
            "split_settings_json",
            encode(split_obj) if split_obj is not None else {},
        )
        fe_id = self.intern_json_setting(
            "feature_engineering_settings",
            "feature_engineering_settings_json",
            {"attr_fun": "sameData"},
        )
        tidy_id = self.intern_json_setting(
            "tidy_covariates_settings",
            "tidy_covariates_settings_json",
            [encode(step) for step in model.preprocessing],
        )
        hp_id = self.intern_json_setting(
            "hyperparameter_settings",
            "hyperparameter_settings_json",
            encode(tuning_obj) if tuning_obj is not None else {},
        )
        design_key = (
            target_id,
            outcome_id,
            tar_id,
            plp_data_id,
            pop_id,
            model_setting_id,
            cov_id,
            sample_id,
            split_id,
            fe_id,
            tidy_id,
            hp_id,
        )
        if design_key not in self._designs:
            cur = self.conn.cursor()
            cur.execute(
                f"INSERT INTO {self.p}model_designs ("
                "target_id, outcome_id, tar_id, plp_data_setting_id, population_setting_id, "
                "model_setting_id, covariate_setting_id, sample_setting_id, split_setting_id, "
                "feature_engineering_setting_id, tidy_covariates_setting_id, "
                "hyperparameter_setting_id) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                design_key,
            )
            self._designs[design_key] = int(cur.lastrowid or 0)
        return self._designs[design_key], target_id, outcome_id, tar_id, plp_data_id, pop_id

    def write_diagnostics(
        self,
        design_id: int,
        db_id: int,
        diagnostics: Diagnostics,
        timestamp: str,
    ) -> None:
        cur = self.conn.cursor()
        cur.execute(
            f"INSERT INTO {self.p}diagnostics "
            "(model_design_id, database_id, execution_date_time) VALUES (?, ?, ?)",
            (design_id, db_id, timestamp),
        )
        diag_id = int(cur.lastrowid or 0)
        for check in diagnostics.checks:
            cur.execute(
                f"INSERT INTO {self.p}diagnostic_summary "
                "(diagnostic_id, probast_id, result_value) VALUES (?, ?, ?)",
                (diag_id, check.id[:50], check.status),
            )

    def write_attrition(
        self,
        performance_id: int,
        outcome_def_id: int,
        attrition: Attrition,
        *,
        withhold_outcomes: bool,
    ) -> None:
        table = suppress_attrition(
            attrition.to_arrow(),
            min_cell_count=self.min_cell,
            withhold_outcomes=withhold_outcomes,
        )
        cur = self.conn.cursor()
        for row in table.to_pylist():
            entries = row.get("entries")
            persons = row.get("persons")
            outcomes = row.get("outcomes")
            if self.min_cell > 1:
                if _is_small(entries, self.min_cell):
                    entries = None
                    persons = None
                    outcomes = None
                if _is_small(persons, self.min_cell):
                    persons = None
                if _is_small(outcomes, self.min_cell) or (
                    entries is not None
                    and outcomes is not None
                    and _is_small(entries - outcomes, self.min_cell)
                ):
                    outcomes = None
            cur.execute(
                f"INSERT INTO {self.p}attrition "
                "(performance_id, outcome_id, description, target_count, unique_people, outcomes) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    performance_id,
                    outcome_def_id,
                    str(row.get("description") or row.get("step") or "")[:1000],
                    entries,
                    persons,
                    outcomes,
                ),
            )

    def write_evaluation(
        self,
        performance_id: int,
        label: str,
        evaluation: Evaluation,
        shared_eval: object,
        predictions: Predictions | None,
    ) -> None:
        from prognos._export.views import ShareableEvaluation

        se = cast("ShareableEvaluation", shared_eval)
        eval_name = _EVAL_LABELS.get(label, label[:10])
        cur = self.conn.cursor()
        n = se.n
        n_outcomes = se.n_outcomes
        outcomes_allowed = _pair_ok(n, n_outcomes, self.min_cell)
        n_shown: float | None = (
            float(n) if (n is not None and _count_ok(n, self.min_cell)) else None
        )
        outcomes_shown: float | None = (
            float(n_outcomes) if (n_outcomes is not None and outcomes_allowed) else None
        )
        if n_shown is None:
            outcomes_shown = None
            outcomes_allowed = False

        stat_rows: list[tuple[int, str, str, float | None]] = [
            (performance_id, eval_name, "populationSize", n_shown),
            (performance_id, eval_name, "outcomeCount", outcomes_shown),
        ]

        is_survival = se.outcome_type == "survival"
        metric_map = _SURVIVAL_METRIC_MAP if is_survival else _BINARY_METRIC_MAP
        has_ci = False
        has_subgroups = False
        for row in se.metrics.to_pylist():
            if row.get("subgroup") is not None:
                has_subgroups = True
                continue
            if row.get("lower") is not None or row.get("upper") is not None:
                has_ci = True
            mname = str(row["metric"])
            horizon = row.get("horizon")
            if is_survival and horizon is not None:
                self._note_dropped(
                    "Survival horizon-specific metrics (auc_at_horizon, brier, calibration, ici) "
                    "have no horizon column in R's evaluation_statistics table"
                )
                continue
            if is_survival and mname in ("c_index_uno", "integrated_brier"):
                self._note_dropped(
                    f"Survival metric '{mname}' has no standard equivalent in R PLP results schema"
                )
                continue
            plp_metric = metric_map.get(mname)
            if plp_metric is None:
                self._note_dropped(
                    f"Metric '{mname}' has no direct equivalent in R PLP's "
                    "evaluation_statistics table"
                )
                continue
            val = _finite(row.get("value")) if outcomes_allowed else None
            stat_rows.append((performance_id, eval_name, plp_metric, val))

        if has_ci:
            self._note_dropped(
                "Bootstrap confidence intervals (lower/upper) are not stored for most metrics "
                "in R's evaluation_statistics table"
            )
        if has_subgroups:
            self._note_dropped(
                "Subgroup discrimination/calibration metrics have no table in R's results schema"
            )
        if se.calibration_curve.num_rows > 0:
            self._note_dropped(
                "Smoothed calibration curves have no table in R's results schema "
                "(only binned calibration_summary is exported)"
            )

        cur.executemany(
            f"INSERT INTO {self.p}evaluation_statistics "
            "(performance_id, evaluation, metric, value) VALUES (?, ?, ?, ?)",
            stat_rows,
        )

        # Calibration summary (binary only; survival has horizons not representable in R schema)
        if is_survival:
            if se.calibration.num_rows > 0:
                self._note_dropped(
                    "Survival calibration_summary by horizon has no horizon column in R schema"
                )
            if se.thresholds.num_rows > 0:
                self._note_dropped(
                    "Survival threshold_summary by horizon has no horizon column in R schema"
                )
        else:
            self._write_calibration_summary(performance_id, eval_name, se, outcomes_allowed)
            self._write_threshold_summary(performance_id, eval_name, se, outcomes_allowed)

        # Prediction distribution
        if predictions is not None and not is_survival:
            self._write_prediction_distribution(
                performance_id, eval_name, predictions, outcomes_allowed
            )

        # Demographic summary (strictly limited to held-out Test and external Validation,
        # matching prognos ShareableEvaluation subgroup rules — never Train/CV)
        if label in ("test", "validation"):
            self._write_demographic_summary(
                performance_id, eval_name, se, predictions, outcomes_allowed, is_survival
            )

    def _write_calibration_summary(
        self,
        performance_id: int,
        eval_name: str,
        se: object,
        outcomes_allowed: bool,
    ) -> None:
        from prognos._export.views import ShareableEvaluation

        shared = cast("ShareableEvaluation", se)
        cal_rows = shared.calibration.to_pylist()
        if not cal_rows:
            return
        total_groups = max(len(cal_rows), 1)
        cur = self.conn.cursor()
        for idx, row in enumerate(cal_rows, start=1):
            n = row.get("n")
            e = row.get("n_outcomes")
            safe = (
                outcomes_allowed
                and n is not None
                and e is not None
                and _pair_ok(n, e, self.min_cell)
            )
            threshold = idx / total_groups
            if safe and n is not None and e is not None:
                cur.execute(
                    f"INSERT INTO {self.p}calibration_summary ("
                    "performance_id, evaluation, prediction_threshold, "
                    "person_count_at_risk, person_count_with_outcome, "
                    "average_predicted_probability, st_dev_predicted_probability, "
                    "min_predicted_probability, p_25_predicted_probability, "
                    "median_predicted_probability, p_75_predicted_probability, "
                    "max_predicted_probability, observed_incidence) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        performance_id,
                        eval_name,
                        threshold,
                        int(n),
                        int(e),
                        _finite(row.get("mean_risk")),
                        None,
                        _finite(row.get("min_risk")),
                        None,
                        None,
                        None,
                        _finite(row.get("max_risk")),
                        _finite(row.get("observed_risk")),
                    ),
                )
            else:
                cur.execute(
                    f"INSERT INTO {self.p}calibration_summary ("
                    "performance_id, evaluation, prediction_threshold, "
                    "person_count_at_risk, person_count_with_outcome, "
                    "average_predicted_probability, st_dev_predicted_probability, "
                    "min_predicted_probability, p_25_predicted_probability, "
                    "median_predicted_probability, p_75_predicted_probability, "
                    "max_predicted_probability, observed_incidence) "
                    "VALUES (?, ?, ?, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL)",
                    (performance_id, eval_name, threshold),
                )

    def _write_threshold_summary(
        self,
        performance_id: int,
        eval_name: str,
        se: object,
        outcomes_allowed: bool,
    ) -> None:
        from prognos._export.views import ShareableEvaluation

        shared = cast("ShareableEvaluation", se)
        rows = shared.thresholds.to_pylist()
        if not rows:
            return
        self._note_dropped(
            "Decision curve / net_benefit values have no column in R's threshold_summary table"
        )
        cur = self.conn.cursor()
        for row in rows:
            thr = _finite(row.get("threshold"))
            tp = row.get("true_positives")
            fp = row.get("false_positives")
            tn = row.get("true_negatives")
            fn = row.get("false_negatives")
            if (
                outcomes_allowed
                and tp is not None
                and fp is not None
                and tn is not None
                and fn is not None
            ):
                tp_i, fp_i, tn_i, fn_i = int(tp), int(fp), int(tn), int(fn)
                pos = tp_i + fp_i
                neg = tn_i + fn_i
                true_c = tp_i + fn_i
                false_c = tn_i + fp_i
                counts = (tp_i, fp_i, tn_i, fn_i, pos, neg, true_c, false_c)
                safe = self.min_cell <= 1 or all(not _is_small(c, self.min_cell) for c in counts)
            else:
                safe = False
            if not safe:
                cur.execute(
                    f"INSERT INTO {self.p}threshold_summary ("
                    "performance_id, evaluation, prediction_threshold, preference_threshold, "
                    "positive_count, negative_count, true_count, false_count, "
                    "true_positive_count, true_negative_count, false_positive_count, "
                    "false_negative_count, f_1_score, accuracy, sensitivity, "
                    "false_negative_rate, false_positive_rate, specificity, "
                    "positive_predictive_value, false_discovery_rate, "
                    "negative_predictive_value, false_omission_rate, "
                    "positive_likelihood_ratio, negative_likelihood_ratio, "
                    "diagnostic_odds_ratio) "
                    "VALUES (?, ?, ?, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, "
                    "NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL)",
                    (performance_id, eval_name, thr),
                )
                continue
            total = tp_i + fp_i + tn_i + fn_i
            sens = _finite(row.get("sensitivity"))
            spec = _finite(row.get("specificity"))
            ppv = _finite(row.get("positive_predictive_value"))
            npv = _finite(row.get("negative_predictive_value"))
            acc = (tp_i + tn_i) / total if total > 0 else None
            fnr = (1.0 - sens) if sens is not None else None
            fpr = (1.0 - spec) if spec is not None else None
            fdr = (1.0 - ppv) if ppv is not None else None
            for_rate = (1.0 - npv) if npv is not None else None
            f1 = (2.0 * tp_i) / (2 * tp_i + fp_i + fn_i) if (2 * tp_i + fp_i + fn_i) > 0 else None
            plr = (sens / fpr) if (sens is not None and fpr is not None and fpr > 0) else None
            nlr = (fnr / spec) if (fnr is not None and spec is not None and spec > 0) else None
            dor = (plr / nlr) if (plr is not None and nlr is not None and nlr > 0) else None
            cur.execute(
                f"INSERT INTO {self.p}threshold_summary ("
                "performance_id, evaluation, prediction_threshold, preference_threshold, "
                "positive_count, negative_count, true_count, false_count, "
                "true_positive_count, true_negative_count, false_positive_count, "
                "false_negative_count, f_1_score, accuracy, sensitivity, "
                "false_negative_rate, false_positive_rate, specificity, "
                "positive_predictive_value, false_discovery_rate, "
                "negative_predictive_value, false_omission_rate, "
                "positive_likelihood_ratio, negative_likelihood_ratio, "
                "diagnostic_odds_ratio) "
                "VALUES (" + ", ".join(["?"] * 25) + ")",
                (
                    performance_id,
                    eval_name,
                    thr,
                    thr,
                    pos,
                    neg,
                    true_c,
                    false_c,
                    tp_i,
                    tn_i,
                    fp_i,
                    fn_i,
                    _finite(f1),
                    _finite(acc),
                    sens,
                    _finite(fnr),
                    _finite(fpr),
                    spec,
                    ppv,
                    _finite(fdr),
                    npv,
                    _finite(for_rate),
                    _finite(plr),
                    _finite(nlr),
                    _finite(dor),
                ),
            )

    def _write_prediction_distribution(
        self,
        performance_id: int,
        eval_name: str,
        predictions: Predictions,
        outcomes_allowed: bool,
    ) -> None:
        table = predictions.to_arrow()
        if "risk" not in table.column_names:
            return
        risk = np.asarray(table.column("risk").to_numpy(zero_copy_only=False), dtype=np.float64)
        outcome = np.asarray(table.column("outcome").to_numpy(zero_copy_only=False), dtype=bool)
        n_total = int(outcome.size)
        n_pos = int(outcome.sum())
        safe_both = outcomes_allowed and _pair_ok(n_total, n_pos, self.min_cell)
        cur = self.conn.cursor()
        for cls_label, mask in ((0, ~outcome), (1, outcome)):
            vals = risk[mask]
            cnt = int(vals.size)
            if (
                not safe_both
                or cnt == 0
                or _is_small(cnt, self.min_cell)
                or _is_small(n_total - cnt, self.min_cell)
            ):
                cur.execute(
                    f"INSERT INTO {self.p}prediction_distribution ("
                    "performance_id, evaluation, class_label, person_count, "
                    "average_predicted_probability, st_dev_predicted_probability, "
                    "min_predicted_probability, p_05_predicted_probability, "
                    "p_25_predicted_probability, median_predicted_probability, "
                    "p_75_predicted_probability, p_95_predicted_probability, "
                    "max_predicted_probability) "
                    "VALUES (?, ?, ?, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL)",
                    (performance_id, eval_name, cls_label),
                )
            else:
                q05, q25, q50, q75, q95 = np.quantile(vals, [0.05, 0.25, 0.50, 0.75, 0.95])
                sd = float(np.std(vals, ddof=1)) if cnt > 1 else 0.0
                cur.execute(
                    f"INSERT INTO {self.p}prediction_distribution ("
                    "performance_id, evaluation, class_label, person_count, "
                    "average_predicted_probability, st_dev_predicted_probability, "
                    "min_predicted_probability, p_05_predicted_probability, "
                    "p_25_predicted_probability, median_predicted_probability, "
                    "p_75_predicted_probability, p_95_predicted_probability, "
                    "max_predicted_probability) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        performance_id,
                        eval_name,
                        cls_label,
                        cnt,
                        float(np.mean(vals)),
                        sd,
                        float(np.min(vals)),
                        float(q05),
                        float(q25),
                        float(q50),
                        float(q75),
                        float(q95),
                        float(np.max(vals)),
                    ),
                )

    def _write_demographic_summary(
        self,
        performance_id: int,
        eval_name: str,
        se: object,
        predictions: Predictions | None,
        outcomes_allowed: bool,
        is_survival: bool,
    ) -> None:
        from prognos._export.views import ShareableEvaluation

        shared = cast("ShareableEvaluation", se)
        cur = self.conn.cursor()

        # When local binary predictions are present, produce PLP's (age_group, gen_group) grid
        # with strict cell + complement + 2D marginal secondary suppression and zero/suppressed
        # indistinguishability.
        if (
            predictions is not None
            and not is_survival
            and "risk" in predictions.to_arrow().column_names
        ):
            tbl = predictions.to_arrow()
            ages = tbl.column("age").to_pylist()
            sexes = tbl.column("sex").to_pylist()
            risks = np.asarray(tbl.column("risk").to_numpy(zero_copy_only=False), dtype=np.float64)
            outcomes = np.asarray(tbl.column("outcome").to_numpy(zero_copy_only=False), dtype=bool)
            cells: dict[tuple[str, str], list[int]] = {}
            for idx, (age, sex) in enumerate(zip(ages, sexes, strict=True)):
                if age is None:
                    age_label = "Unknown"
                else:
                    lo = (int(age) // 10) * 10
                    age_label = f"{lo}-{lo + 9}"
                sex_label = str(sex or "unknown").upper()
                cells.setdefault((age_label, sex_label), []).append(idx)

            age_labels = sorted({a for a, _ in cells})
            sex_labels = sorted({s for _, s in cells})
            grid_keys = [(a, s) for a in age_labels for s in sex_labels]
            n_map = {k: len(cells.get(k, ())) for k in grid_keys}
            e_map = {k: (int(outcomes[cells[k]].sum()) if k in cells else 0) for k in grid_keys}

            if not outcomes_allowed:
                hidden: set[tuple[str, str]] = set(grid_keys)
            elif self.min_cell > 1:
                hidden = {
                    k
                    for k in grid_keys
                    if n_map[k] > 0 and not _pair_ok(n_map[k], e_map[k], self.min_cell)
                }
            else:
                hidden = set()

            if self.min_cell > 1 and outcomes_allowed:
                changed = True
                while changed:
                    changed = False
                    # If any cell is suppressed, blank all zero-count grid cells so 0 cannot
                    # be distinguished from suppressed 1..min_cell-1 counts.
                    if hidden:
                        for k in grid_keys:
                            if n_map[k] == 0 and k not in hidden:
                                hidden.add(k)
                                changed = True
                    shown_keys = [k for k in grid_keys if k not in hidden]
                    if not shown_keys or not hidden:
                        break
                    # 1. Grand total remainder check
                    rem_n = sum(n_map[k] for k in hidden)
                    rem_e = sum(e_map[k] for k in hidden)
                    rem_nz = sum(1 for k in hidden if n_map[k] > 0)
                    if rem_n > 0 and (
                        rem_nz < 2
                        or _is_small(rem_n, self.min_cell)
                        or _is_small(rem_e, self.min_cell)
                        or _is_small(rem_n - rem_e, self.min_cell)
                    ):
                        hidden.add(min(shown_keys, key=lambda k: (n_map[k], e_map[k])))
                        changed = True
                        continue
                    # 2. Row marginal (age_group) check
                    for a in age_labels:
                        r_hid = [k for k in grid_keys if k[0] == a and k in hidden]
                        r_shw = [k for k in grid_keys if k[0] == a and k not in hidden]
                        if not r_hid or not r_shw:
                            continue
                        r_hn = sum(n_map[k] for k in r_hid)
                        if r_hn == 0:
                            continue
                        r_he = sum(e_map[k] for k in r_hid)
                        r_nz_hid = sum(1 for k in r_hid if n_map[k] > 0)
                        if (
                            r_nz_hid < 2
                            or _is_small(r_hn, self.min_cell)
                            or _is_small(r_he, self.min_cell)
                            or _is_small(r_hn - r_he, self.min_cell)
                        ):
                            hidden.add(min(r_shw, key=lambda k: (n_map[k], e_map[k])))
                            changed = True
                            break
                    if changed:
                        continue
                    # 3. Column marginal (gen_group) check
                    for s in sex_labels:
                        c_hid = [k for k in grid_keys if k[1] == s and k in hidden]
                        c_shw = [k for k in grid_keys if k[1] == s and k not in hidden]
                        if not c_hid or not c_shw:
                            continue
                        c_hn = sum(n_map[k] for k in c_hid)
                        if c_hn == 0:
                            continue
                        c_he = sum(e_map[k] for k in c_hid)
                        c_nz_hid = sum(1 for k in c_hid if n_map[k] > 0)
                        if (
                            c_nz_hid < 2
                            or _is_small(c_hn, self.min_cell)
                            or _is_small(c_he, self.min_cell)
                            or _is_small(c_hn - c_he, self.min_cell)
                        ):
                            hidden.add(min(c_shw, key=lambda k: (n_map[k], e_map[k])))
                            changed = True
                            break

            emit_keys = grid_keys if hidden else sorted(cells)
            for age_label, sex_label in emit_keys:
                if (age_label, sex_label) in hidden:
                    cur.execute(
                        f"INSERT INTO {self.p}demographic_summary ("
                        "performance_id, evaluation, age_group, gen_group, "
                        "person_count_at_risk, person_count_with_outcome, "
                        "average_predicted_probability, st_dev_predicted_probability, "
                        "min_predicted_probability, p_25_predicted_probability, "
                        "p_50_predicted_probability, p_75_predicted_probability, "
                        "max_predicted_probability) "
                        "VALUES (?, ?, ?, ?, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL)",
                        (performance_id, eval_name, age_label[:20], sex_label[:20]),
                    )
                else:
                    idxs = cells[(age_label, sex_label)]
                    vals = risks[idxs]
                    n_c = int(vals.size)
                    e_c = int(outcomes[idxs].sum())
                    q25, q50, q75 = np.quantile(vals, [0.25, 0.50, 0.75])
                    sd = float(np.std(vals, ddof=1)) if n_c > 1 else 0.0
                    cur.execute(
                        f"INSERT INTO {self.p}demographic_summary ("
                        "performance_id, evaluation, age_group, gen_group, "
                        "person_count_at_risk, person_count_with_outcome, "
                        "average_predicted_probability, st_dev_predicted_probability, "
                        "min_predicted_probability, p_25_predicted_probability, "
                        "p_50_predicted_probability, p_75_predicted_probability, "
                        "max_predicted_probability) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            performance_id,
                            eval_name,
                            age_label[:20],
                            sex_label[:20],
                            n_c,
                            e_c,
                            float(np.mean(vals)),
                            sd,
                            float(np.min(vals)),
                            float(q25),
                            float(q50),
                            float(q75),
                            float(np.max(vals)),
                        ),
                    )
            return

        # Fallback from already-suppressed ShareableEvaluation.subgroups
        for row in shared.subgroups.to_pylist():
            sg = str(row["subgroup"])
            n_s = row.get("n")
            e_s = row.get("n_outcomes")
            age_group, gen_group = "All", "All"
            if sg.startswith("age_group="):
                age_group = sg.split("=", 1)[1]
            elif sg.startswith("sex="):
                gen_group = sg.split("=", 1)[1].upper()
            else:
                continue
            safe = outcomes_allowed and _pair_ok(n_s, e_s, self.min_cell)
            cur.execute(
                f"INSERT INTO {self.p}demographic_summary ("
                "performance_id, evaluation, age_group, gen_group, "
                "person_count_at_risk, person_count_with_outcome, "
                "average_predicted_probability, st_dev_predicted_probability, "
                "min_predicted_probability, p_25_predicted_probability, "
                "p_50_predicted_probability, p_75_predicted_probability, "
                "max_predicted_probability) "
                "VALUES (?, ?, ?, ?, ?, ?, NULL, NULL, NULL, NULL, NULL, NULL, NULL)",
                (
                    performance_id,
                    eval_name,
                    age_group[:20],
                    gen_group[:20],
                    int(n_s) if (safe and n_s is not None) else None,
                    int(e_s) if (safe and e_s is not None) else None,
                ),
            )

    def write_covariate_summary(
        self,
        performance_id: int,
        model: Model,
        summary_table: object,
        *,
        n_total: int | None,
        e_total: int | None,
        withhold_outcomes: bool,
    ) -> None:
        import pyarrow as pa

        table = cast("pa.Table", summary_table)
        if table.num_rows == 0:
            return
        imp_table = model.importance
        imp_by_id: dict[int, float] = {}
        if imp_table is not None:
            for r in imp_table.to_pylist():
                imp_by_id[int(r["covariate_id"])] = float(r["value"])
        concept_by_id: dict[int, int] = {}
        ref = model._input_reference
        if "covariate_id" in ref.column_names and "concept_id" in ref.column_names:
            for r in ref.select(["covariate_id", "concept_id"]).to_pylist():
                concept_by_id[int(r["covariate_id"])] = (
                    0 if r["concept_id"] is None else int(r["concept_id"])
                )

        cur = self.conn.cursor()
        for row in table.to_pylist():
            cid = int(row["covariate_id"])
            val = imp_by_id.get(cid, 0.0)
            if imp_by_id and val == 0.0:
                continue
            cname = str(row.get("name") or f"covariate {cid}")[:1000]
            concept_id = concept_by_id.get(cid, 0)

            cnt = row.get("count")
            cnt_out = row.get("count_outcome")
            cnt_no = row.get("count_no_outcome")

            # Strict cell & complement check
            cnt_ok = _count_ok(cnt, self.min_cell) and (
                n_total is None or cnt is None or not _is_small(n_total - int(cnt), self.min_cell)
            )
            out_ok = (
                not withhold_outcomes
                and cnt_ok
                and _count_ok(cnt_out, self.min_cell)
                and _count_ok(cnt_no, self.min_cell)
                and (
                    e_total is None
                    or cnt_out is None
                    or not _is_small(e_total - int(cnt_out), self.min_cell)
                )
                and (
                    n_total is None
                    or e_total is None
                    or cnt_no is None
                    or not _is_small((n_total - e_total) - int(cnt_no), self.min_cell)
                )
            )
            if not out_ok and not withhold_outcomes and self.min_cell > 1:
                # If either outcome-stratified count is unsafe, blank ALL count/mean cols
                # in the row so the omitted outcome count cannot be inverted from total count.
                cnt_ok = False

            mean_all = _finite(row.get("mean")) if cnt_ok else None
            sd_all = _finite(row.get("sd")) if cnt_ok else None
            mean_out = _finite(row.get("mean_outcome")) if out_ok else None
            sd_out = _finite(row.get("sd_outcome")) if out_ok else None
            mean_no = _finite(row.get("mean_no_outcome")) if out_ok else None
            sd_no = _finite(row.get("sd_no_outcome")) if out_ok else None

            smd: float | None = None
            if (
                out_ok
                and mean_out is not None
                and mean_no is not None
                and sd_out is not None
                and sd_no is not None
            ):
                denom = math.sqrt((sd_out**2 + sd_no**2) / 2.0)
                smd = (mean_out - mean_no) / denom if denom > 0 else 0.0

            cur.execute(
                f"INSERT INTO {self.p}covariate_summary ("
                "performance_id, covariate_id, covariate_name, concept_id, covariate_value, "
                "covariate_count, covariate_mean, covariate_st_dev, "
                "with_no_outcome_covariate_count, with_no_outcome_covariate_mean, "
                "with_no_outcome_covariate_st_dev, with_outcome_covariate_count, "
                "with_outcome_covariate_mean, with_outcome_covariate_st_dev, "
                "standardized_mean_diff) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    performance_id,
                    cid,
                    cname,
                    concept_id,
                    float(val),
                    int(cnt) if cnt_ok and cnt is not None else None,
                    mean_all,
                    sd_all,
                    int(cnt_no) if out_ok and cnt_no is not None else None,
                    mean_no,
                    sd_no,
                    int(cnt_out) if out_ok and cnt_out is not None else None,
                    mean_out,
                    sd_out,
                    _finite(smd),
                ),
            )

    def write_development(self, result: DevelopmentResult) -> None:
        shared = shareable_development(result, min_cell_count=self.min_cell)
        model = result.model
        design_id, target_id, outcome_id, tar_id, plp_data_id, pop_id = self.intern_design(
            model,
            split_obj=result.analysis.split,
            tuning_obj=result.analysis.tuning,
            sample_size=result.analysis.max_persons,
        )
        self._developed_designs[self._model_design_key(model)] = design_id
        db_id = self.intern_database(model.development.source)
        ts = result.provenance.created.isoformat()
        cur = self.conn.cursor()

        # Model row (never leak host filesystem paths in plp_model_file!)
        if (design_id, db_id) not in self._models:
            train_details = {
                "analysisId": result.analysis.name or result.provenance.spec_hash[:12],
                "modelName": type(model.estimator).__name__,
                "specHash": result.provenance.spec_hash,
            }
            cur.execute(
                f"INSERT INTO {self.p}models ("
                "analysis_id, model_design_id, database_id, model_type, plp_model_file, "
                "train_details, preprocessing, execution_date_time, training_time, intercept) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    (result.analysis.name or result.provenance.spec_hash[:12])[:50],
                    design_id,
                    db_id,
                    model.outcome_type,
                    "",
                    _canonical_json(train_details),
                    _canonical_json([encode(step) for step in model.preprocessing]),
                    ts,
                    "",
                    model.intercept,
                ),
            )
            self._models[(design_id, db_id)] = int(cur.lastrowid or 0)

        self.write_diagnostics(design_id, db_id, result.diagnostics, ts)

        cur.execute(
            f"INSERT INTO {self.p}performances ("
            "model_design_id, development_database_id, validation_database_id, "
            "target_id, outcome_id, tar_id, plp_data_setting_id, population_setting_id, "
            "model_development, execution_date_time, plp_version) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                design_id,
                db_id,
                db_id,
                target_id,
                outcome_id,
                tar_id,
                plp_data_id,
                pop_id,
                1,
                ts,
                PLP_VERSION,
            ),
        )
        perf_id = int(cur.lastrowid or 0)

        outcomes_withheld = shared.n_outcomes is None
        self.write_attrition(
            perf_id,
            _cohort_def_id(model.problem.outcome),
            result.attrition,
            withhold_outcomes=outcomes_withheld,
        )

        local_preds: dict[str, Predictions] | None = None
        try:
            local_preds = {str(k): v for k, v in result.predictions.items()}
        except DataError:
            local_preds = None

        raw_evals: dict[str, Evaluation] = {str(k): v for k, v in result.evaluation.items()}
        for label, shared_eval in shared.evaluations.items():
            raw_eval = raw_evals[label]
            preds = local_preds.get(label) if local_preds is not None else None
            self.write_evaluation(perf_id, label, raw_eval, shared_eval, preds)

        self.write_covariate_summary(
            perf_id,
            model,
            shared.covariate_summary,
            n_total=model.development.n,
            e_total=model.development.n_outcomes,
            withhold_outcomes=outcomes_withheld,
        )
        self.transferred.append(
            f"DevelopmentResult ({result.analysis.name or type(model.estimator).__name__}) "
            f"-> performance_id={perf_id}"
        )

    def write_validation(self, result: ValidationResult) -> None:
        shared = shareable_validation(result, min_cell_count=self.min_cell)
        model = result.model
        design_key = self._model_design_key(model)
        design_id = self._developed_designs.get(design_key)
        if design_id is None:
            split_obj, tuning_obj, sample_size = self._dev_design_params.get(
                design_key, (None, None, None)
            )
            design_id, _, _, _, _, _ = self.intern_design(
                model,
                split_obj=split_obj,
                tuning_obj=tuning_obj,
                sample_size=sample_size,
            )
            self._developed_designs[design_key] = design_id
        dev_db_id = self.intern_database(model.development.source)
        val_db_id = self.intern_database(result._source)

        val_problem = result.problem
        val_target_id = self.intern_cohort(val_problem.target)
        val_outcome_id = self.intern_cohort(val_problem.outcome)
        val_tar_id = self.intern_tar(val_problem.time_at_risk)
        val_plp_data_id = self.intern_json_setting(
            "plp_data_settings",
            "plp_data_settings_json",
            {
                "firstExposureOnly": val_problem.first_entry_only,
                "washoutPeriod": val_problem.min_prior_observation,
                "sampleSize": None,
            },
        )
        val_pop_id = self.intern_json_setting(
            "population_settings",
            "population_settings_json",
            _population_settings_dict(val_problem, binary=model.outcome_type == "binary"),
        )
        ts = result.provenance.created.isoformat()
        self.write_diagnostics(design_id, val_db_id, result.diagnostics, ts)

        cur = self.conn.cursor()
        cur.execute(
            f"INSERT INTO {self.p}performances ("
            "model_design_id, development_database_id, validation_database_id, "
            "target_id, outcome_id, tar_id, plp_data_setting_id, population_setting_id, "
            "model_development, execution_date_time, plp_version) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                design_id,
                dev_db_id,
                val_db_id,
                val_target_id,
                val_outcome_id,
                val_tar_id,
                val_plp_data_id,
                val_pop_id,
                0,
                ts,
                PLP_VERSION,
            ),
        )
        perf_id = int(cur.lastrowid or 0)

        shared_val_eval = shared.evaluations["validation"]
        withhold_outcomes = shared.n_outcomes is None
        self.write_attrition(
            perf_id,
            _cohort_def_id(val_problem.outcome),
            result.attrition,
            withhold_outcomes=withhold_outcomes,
        )

        local_preds: Predictions | None = None
        try:
            local_preds = result.predictions
        except DataError:
            local_preds = None

        self.write_evaluation(
            perf_id, "validation", result.evaluation, shared_val_eval, local_preds
        )

        if result.recalibration is not None or model.adjustment is not None:
            self._note_dropped(
                "Recalibration adjustments / cross-fitted recalibration evaluations are not "
                "written as R recalibration model links"
            )
        val_label = result._name or (result._source.name if result._source else "validation")
        self.transferred.append(f"ValidationResult ({val_label}) -> performance_id={perf_id}")


def _population_settings_dict(problem: Problem, *, binary: bool) -> dict[str, object]:
    tar = problem.time_at_risk
    require_tar = problem.incomplete_follow_up != "keep"
    include_all = problem.incomplete_follow_up != "drop"
    min_tar = (tar.end - tar.start) if (require_tar and tar.start_anchor == tar.end_anchor) else 0
    return {
        "binary": binary,
        "includeAllOutcomes": include_all,
        "firstExposureOnly": problem.first_entry_only,
        "washoutPeriod": problem.min_prior_observation,
        "removeSubjectsWithPriorOutcome": problem.prior_outcome == "exclude",
        "priorOutcomeLookback": 99999
        if problem.prior_outcome_lookback is None
        else problem.prior_outcome_lookback + 1,
        "requireTimeAtRisk": require_tar,
        "minTimeAtRisk": min_tar,
        "riskWindowStart": tar.start,
        "startAnchor": _anchor_text(tar.start_anchor),
        "riskWindowEnd": tar.end,
        "endAnchor": _anchor_text(tar.end_anchor),
        "restrictTarToCohortEnd": False,
        "attr_class": "populationSettings",
    }


def _flatten_results(
    results: DevelopmentResult
    | ValidationResult
    | StudyResult
    | Sequence[DevelopmentResult | ValidationResult],
) -> list[DevelopmentResult | ValidationResult]:
    if isinstance(results, DevelopmentResult | ValidationResult):
        return [results]
    if isinstance(results, Recalibration):
        raise SpecError(
            message(
                "export_results cannot take a Recalibration directly.",
                "R PatientLevelPrediction's results schema stores development and validation "
                "results, not recalibration adjustments.",
                "Pass recalibration.validation instead.",
                type(results).__name__,
            )
        )
    if isinstance(results, StudyResult):
        return [*results.developments, *results.validations]
    if isinstance(results, str | bytes) or not isinstance(results, Sequence):
        raise SpecError(
            message(
                "export_results expected a DevelopmentResult, ValidationResult, StudyResult, "
                "or sequence of results.",
                "Other objects cannot be written to the PLP SQLite results schema.",
                "Pass a result returned by develop, validate or run.",
                type(results).__name__,
            )
        )
    items: list[DevelopmentResult | ValidationResult] = []
    for item in results:
        if isinstance(item, Recalibration):
            raise SpecError(
                message(
                    "export_results sequence contains a Recalibration.",
                    "R PatientLevelPrediction's results schema stores development and validation "
                    "results, not recalibration adjustments.",
                    "Pass recalibration.validation instead.",
                    type(item).__name__,
                )
            )
        if not isinstance(item, DevelopmentResult | ValidationResult):
            raise SpecError(
                message(
                    f"export_results sequence contains unsupported item {type(item).__name__}.",
                    "Every item must be a DevelopmentResult or ValidationResult.",
                    "Pass only development or validation results.",
                    type(item).__name__,
                )
            )
        items.append(item)
    return items


def export_results_sqlite(
    results: DevelopmentResult
    | ValidationResult
    | StudyResult
    | Sequence[DevelopmentResult | ValidationResult],
    path: str | os.PathLike[str],
    *,
    min_cell_count: int = 5,
    table_prefix: str = "plp_",
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Write prognos results to a new PLP 6.7.0 SQLite database.

    Returns ``(transferred, dropped)`` tuples for `BridgeReport`.
    """
    if isinstance(min_cell_count, bool) or not isinstance(min_cell_count, int):
        raise SpecError(
            message(
                "min_cell_count must be a non-negative integer.",
                "Counts below min_cell_count are suppressed.",
                "Pass an integer such as 5, or 0 to suppress nothing.",
                min_cell_count,
            )
        )
    check_minimum(min_cell_count)
    prefix = normalize_table_prefix(table_prefix)
    items = _flatten_results(results)

    target = Path(path)
    if target.exists() or target.is_symlink():
        raise DataError(
            message(
                f"The SQLite output path already exists: {target}.",
                "prognos writes its own PLP results database and never appends to or "
                "overwrites an existing file.",
                "Choose a new path or delete the existing file first.",
                str(target),
            )
        )
    target.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(target))
    try:
        writer = _PlpWriter(conn, prefix, min_cell_count)
        writer.init_schema()
        for item in items:
            if isinstance(item, DevelopmentResult):
                writer.register_development_design(item)
        for item in items:
            if isinstance(item, DevelopmentResult):
                writer.write_development(item)
            else:
                writer.write_validation(item)
        fk_errors = conn.execute("PRAGMA foreign_key_check").fetchall()
        if fk_errors:  # pragma: no cover - internal consistency guard
            raise DataError(
                message(
                    "Foreign key check failed on exported PLP SQLite database.",
                    f"Violations: {fk_errors[:5]}",
                    "Report this to the prognos developers.",
                    fk_errors[:5],
                )
            )
        conn.commit()
    except Exception:
        conn.close()
        target.unlink(missing_ok=True)
        raise
    else:
        conn.close()

    return tuple(writer.transferred), tuple(writer.dropped)
