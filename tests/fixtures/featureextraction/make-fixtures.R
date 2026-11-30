# Reference covariates from R FeatureExtraction on Eunomia (GiBleed), for parity tests.
#
# Target: cohort 1 (celecoxib new users), one entry per person, so subject_id is the row id.
# Every window ends on day 0, FeatureExtraction's default; prognos is compared with end day 0.
# Run from this folder:  Rscript make-fixtures.R
# Eunomia is synthetic data, so the per-person rows may be committed.
if (!nzchar(Sys.getenv("EUNOMIA_DATA_FOLDER"))) {
  Sys.setenv(EUNOMIA_DATA_FOLDER = tempdir())
}
library(FeatureExtraction)

connectionDetails <- Eunomia::getEunomiaConnectionDetails()
Eunomia::createCohorts(connectionDetails)
connection <- DatabaseConnector::connect(connectionDetails)

settings <- createCovariateSettings(
  useDemographicsGender = TRUE, useDemographicsAge = TRUE, useDemographicsAgeGroup = TRUE,
  useDemographicsRace = TRUE, useDemographicsEthnicity = TRUE,
  useDemographicsIndexYear = TRUE, useDemographicsIndexMonth = TRUE,
  useConditionOccurrenceLongTerm = TRUE, useConditionOccurrenceShortTerm = TRUE,
  useConditionEraLongTerm = TRUE, useConditionEraShortTerm = TRUE,
  useConditionGroupEraLongTerm = TRUE,
  useDrugExposureLongTerm = TRUE, useDrugExposureShortTerm = TRUE,
  useDrugEraLongTerm = TRUE, useDrugGroupEraLongTerm = TRUE,
  useProcedureOccurrenceLongTerm = TRUE, useDeviceExposureLongTerm = TRUE,
  useMeasurementLongTerm = TRUE, useObservationLongTerm = TRUE,
  useMeasurementValueLongTerm = TRUE, useMeasurementRangeGroupLongTerm = TRUE,
  useDistinctConditionCountLongTerm = TRUE, useDistinctIngredientCountLongTerm = TRUE,
  useDistinctProcedureCountLongTerm = TRUE, useDistinctMeasurementCountLongTerm = TRUE,
  useDistinctObservationCountLongTerm = TRUE,
  useVisitCountLongTerm = TRUE, useVisitConceptCountLongTerm = TRUE,
  useCharlsonIndex = TRUE, useDcsi = TRUE, useChads2 = TRUE, useChads2Vasc = TRUE,
  longTermStartDays = -365, shortTermStartDays = -30, endDays = 0
)

covariateData <- getDbCovariateData(
  connection = connection,
  cdmDatabaseSchema = "main",
  cohortDatabaseSchema = "main",
  cohortTable = "cohort",
  cohortIds = 1,
  rowIdField = "subject_id",
  covariateSettings = settings
)

write <- function(table, name) {
  data <- as.data.frame(dplyr::collect(table))
  names(data) <- SqlRender::camelCaseToSnakeCase(names(data))
  arrow::write_parquet(data, paste0(name, ".parquet"))
  cat(name, nrow(data), "rows\n")
}
write(covariateData$covariates, "covariates")
write(covariateData$covariateRef, "covariate_ref")
write(covariateData$analysisRef, "analysis_ref")
writeLines(c(
  paste("FeatureExtraction", packageVersion("FeatureExtraction")),
  paste("Eunomia", packageVersion("Eunomia")),
  paste("R", getRversion())
), "versions.txt")
DatabaseConnector::disconnect(connection)
