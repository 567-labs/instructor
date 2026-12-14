"""Measure pytest processes without instrumenting the subprocesses tests launch."""

import os

import pytest
from coverage import Coverage

MEASUREMENT = pytest.StashKey[Coverage]()


@pytest.hookimpl(tryfirst=True)
def pytest_load_initial_conftests(early_config: pytest.Config) -> None:
    if (
        os.environ.get("INSTRUCTOR_CI_WORKERS", "0") != "0"
        and "PYTEST_XDIST_WORKER" not in os.environ
    ):
        return  # The xdist controller schedules tests but does not run them.
    measurement = Coverage(
        branch=os.environ["INSTRUCTOR_CI_BRANCH_COVERAGE"] == "1", data_suffix=True
    )
    early_config.stash[MEASUREMENT] = measurement
    measurement.start()


@pytest.hookimpl(tryfirst=True)
def pytest_sessionfinish(session: pytest.Session) -> None:
    measurement = session.config.stash.get(MEASUREMENT, None)
    if measurement is not None:
        measurement.stop()
        measurement.save()
