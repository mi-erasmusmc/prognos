"""A first model with prognos on Eunomia, the small synthetic OMOP database.

Run it from any folder; it writes its files into the current folder:

    uv run --project /path/to/prognos python /path/to/prognos/examples/first_model.py
"""

import prognos as pg

# People starting celecoxib (cohort 1); gastrointestinal bleeding (cohort 3) within a year.
problem = pg.Problem(
    target=pg.Cohort(1, name="Celecoxib new users"),
    outcome=pg.Cohort(3, name="Gastrointestinal bleeding"),
    time_at_risk=pg.TimeAtRisk(1, 365),
)

with pg.eunomia() as cdm:  # downloads Eunomia on first use (a few megabytes)
    result = pg.develop(problem, cdm)  # lasso logistic regression, tuned by cross-validation

print(result.diagnostics)  # is the design sound?
print(result)  # size and performance on the held-out test set
print(result.attrition)  # how the population shrank from the target cohort
for row in result.model.importance.to_pylist():  # the covariates the model kept
    print(f"{row['value']:8.3f}  {row['name']}")

result.report("report.html")  # open in a browser: follows the TRIPOD+AI checklist
result.evaluation["test"].plot("calibration").savefig("calibration.png")
result.model.save("gi_bleed_model")  # a folder of data files: no code, no patient-level data
result.export("export", min_cell_count=5)  # aggregates that are safe to share

# Validate the saved model. Here it is the same database, so prognos says that this is
# not an external validation.
model = pg.Model.load("gi_bleed_model")
with pg.eunomia() as cdm:
    validation = pg.validate(model, cdm)
print(validation)
recalibration = pg.recalibrate(validation)
recalibration.report("validation.html")
