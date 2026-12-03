# Contributing to prognos

Thank you for your interest in contributing to `prognos`! We follow the standard OHDSI
fork-and-pull workflow.

## Prerequisites

- **Python 3.11+**
- **[uv](https://docs.astral.sh/uv/)** for environment and dependency management
- **Rust >= 1.85** (required to build the native Parquet/CSR extension in `rust/`)
- **Optional (Linux / macOS):** CMake and a C++17 compiler if developing against the `cyclops` extra
  (on macOS, `brew install libomp` is also required)

## Development setup

1. Fork `mi-erasmusmc/prognos` on GitHub and clone your fork:

   ```bash
   git clone https://github.com/<your-username>/prognos.git
   cd prognos
   ```

2. Install the package and development tools:

   ```bash
   uv sync                                              # core + dev tools
   uv sync --extra cyclops --extra cohorts --extra plots  # Linux / macOS optional backends
   # On Windows (no cyclops wheel yet):
   # uv sync --extra cohorts --extra plots
   ```

3. *(Optional)* Install the local pre-commit hooks:

   ```bash
   uv run pre-commit install
   ```

## Running tests and checks

Every pull request must pass the same checks run by CI:

```bash
uv run ruff check
uv run ruff format --check
uv run ty check --error-on-warning
uv run lint-imports
uv run python tools/check_journeys.py
uv run --group docs mkdocs build --strict
uv run pytest                  # fast unit & integration tests
uv run pytest --runslow        # full suite including end-to-end Eunomia journeys
```

PostgreSQL integration tests run against any local PostgreSQL server when
`PROGNOS_TEST_POSTGRESQL` is set (see `.github/workflows/ci.yml` for the exact setup).

## Architecture conventions

- **Specifications are immutable and side-effect free:** objects such as `Problem`, `Covariates`,
  `Split`, estimators, `Analysis`, and `Study` are frozen dataclasses that validate inputs on
  construction and perform no I/O or computation.
- **Module-level functions do the work:** functions such as `extract`, `split`, `fit`, `predict`,
  `evaluate`, `develop`, `validate`, `recalibrate`, and `run` never mutate inputs and return
  immutable artifacts carrying provenance.
- **Layer boundaries are enforced:** `uv run lint-imports` validates the module layering defined
  under `[tool.importlinter]` in `pyproject.toml`.
- **Privacy by default:** never include patient-level rows, credentials, or local host/schema paths
  in exported artifacts, logs, error messages, or test fixtures.

## Submitting a pull request

1. Create a feature or fix branch from `main`.
2. Add or update unit/integration tests for your change.
3. Update relevant documentation in `docs/` if public behavior changes.
4. Ensure all checks above pass locally, then open a pull request against `mi-erasmusmc/prognos:main`.

By contributing to `prognos`, you agree that your contributions will be licensed under the
[Apache License 2.0](LICENSE).
