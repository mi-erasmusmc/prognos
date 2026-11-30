# Synthetic Eunomia R Parity Fixtures (`eunomia-p1a`)

All Parquet, JSON, CSV, RDS, and DuckDB files in this directory were generated strictly from the
public synthetic **OHDSI Eunomia GiBleed** dataset (Copyright Observational Health Data Sciences
and Informatics, Apache License 2.0) using R `PatientLevelPrediction` 6.7.0,
`FeatureExtraction` 3.13.0, and `Cyclops` 3.7.1.

No real patient data is contained in these files. They serve as frozen reference outputs for
stage-by-stage parity tests (population labeling, preprocessing, Cyclops logistic/Cox fitting,
evaluation metrics, and the `prognos.bridge.plp` interoperability layer).
