r"""Load prognos' Eunomia database into PostgreSQL, for the PostgreSQL tests and tutorials.

Usage:

    uv run python tools/postgres_eunomia.py [URI] [--cdm-schema cdm] [--cohort-schema results]
        [--force]

URI defaults to the environment variable PROGNOS_TEST_POSTGRESQL. The CDM tables of the
Eunomia GiBleed DuckDB file (the one ``pg.eunomia()`` copies) go to the CDM schema with
the column types of the OMOP CDM 5.3 PostgreSQL DDL, so that dates are DATE and
measurement values NUMERIC; the cohort table with R Eunomia's four cohorts goes to the
cohort schema. Running it again does nothing unless the Eunomia build changed or
``--force`` is given. It replaces only Eunomia's tables in those schemas.

A server for local use:

    docker run -d --name prognos-test-pg -e POSTGRES_PASSWORD=prognos -p 55432:5432 \
        postgres:17-alpine
    export PROGNOS_TEST_POSTGRESQL=postgresql://postgres:prognos@localhost:55432/postgres
"""

from __future__ import annotations

import argparse
import os
import sys
import time

from prognos._db.connection import import_postgresql_driver
from prognos._db.eunomia import copy_to_postgresql

ENVIRONMENT_VARIABLE = "PROGNOS_TEST_POSTGRESQL"


def main(argv: list[str] | None = None) -> int:
    """Run the tool; return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("uri", nargs="?", default=os.environ.get(ENVIRONMENT_VARIABLE))
    parser.add_argument("--cdm-schema", default="cdm")
    parser.add_argument("--cohort-schema", default="results")
    parser.add_argument("--force", action="store_true", help="copy even if already loaded")
    args = parser.parse_args(argv)
    if not args.uri:
        parser.error(f"give a postgresql:// URI or set {ENVIRONMENT_VARIABLE}")
    driver = import_postgresql_driver()
    started = time.perf_counter()
    with driver.connect(args.uri, autocommit=True) as connection:
        copied = copy_to_postgresql(
            connection,
            cdm_schema=args.cdm_schema,
            cohort_schema=args.cohort_schema,
            force=args.force,
        )
    seconds = time.perf_counter() - started
    if copied:
        sys.stdout.write(
            f"Copied Eunomia into {args.cdm_schema} and {args.cohort_schema} in {seconds:.1f} s.\n"
        )
    else:
        sys.stdout.write(f"Eunomia is already in {args.cdm_schema} and {args.cohort_schema}.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
