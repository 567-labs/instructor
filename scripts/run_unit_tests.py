"""Run an offline test group in isolated pytest workers and combine their coverage."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import NamedTuple


class UnitGroup(NamedTuple):
    paths: tuple[str, ...]
    workers: int


# More specific paths come first so each test belongs to exactly one group.
UNIT_GROUPS = {
    "focused": UnitGroup(
        (
            "tests/cli",
            "tests/coverage",
            "tests/test_batch_processor_coverage.py",
            "tests/v2/decisions",
            "tests/v2/test_responses_native.py",
            "tests/v2/test_handlers_parametrized.py",
        ),
        2,
    ),
    "v2": UnitGroup(("tests/v2",), 4),
    "core": UnitGroup(("tests",), 2),
}


def group_for_path(path: str) -> str:
    for name, group in UNIT_GROUPS.items():
        if any(path == root or path.startswith(root + "/") for root in group.paths):
            return name
    raise ValueError(f"Path is outside the unit test groups: {path}")


def pytest_arguments(name: str) -> list[str]:
    roots = UNIT_GROUPS[name].paths
    separate = ["tests/docs", "tests/llm"]
    for other, group in UNIT_GROUPS.items():
        if other != name:
            separate.extend(group.paths)
    args = [*roots]
    args.extend(
        "--ignore=" + path
        for path in separate
        if any(path.startswith(root + "/") for root in roots)
    )
    args.extend(["--strict-config", "--strict-markers", "-m", "not llm"])
    categories = ["DeprecationWarning", "PendingDeprecationWarning", "FutureWarning"]
    if name == "focused":
        categories += [
            "pytest.PytestUnraisableExceptionWarning",
            "pytest.PytestUnhandledThreadExceptionWarning",
        ]
    for category in categories:
        args.extend(["-W", f"error::{category}"])
    if name == "focused" and sys.version_info[:2] in ((3, 14), (3, 15)):
        # Show Cohere 7.3.2's two constructor warnings. All other deprecations still fail.
        args.extend(
            [
                "-W",
                "default:'asyncio.iscoroutinefunction' is deprecated:DeprecationWarning:cohere.client",
            ]
        )
    return args


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=UNIT_GROUPS)
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    workers = args.workers
    if workers is None:
        workers = min(UNIT_GROUPS[args.group].workers, os.cpu_count() or 1)
    if workers < 0:
        parser.error("--workers must be nonnegative")

    destination = Path(os.environ.get("COVERAGE_FILE", ".coverage")).resolve()
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        directory = Path(temporary)
        data = directory / ".coverage"
        env = {
            **os.environ,
            "COVERAGE_FILE": str(data),
            "INSTRUCTOR_CI_WORKERS": str(workers),
            "COVERAGE_RCFILE": str(Path(".coveragerc").resolve()),
            "INSTRUCTOR_CI_BRANCH_COVERAGE": str(
                int(args.group != "focused" or sys.version_info[:2] == (3, 11))
            ),
        }
        coverage = [sys.executable, "-m", "coverage"]
        pytest = [
            "-m",
            "pytest",
            "-p",
            "scripts.ci_worker_coverage",
            *pytest_arguments(args.group),
            "-n",
            str(workers),
            "--dist=worksteal",
        ]
        subprocess.run([sys.executable, *pytest], env=env, check=True)
        subprocess.run([*coverage, "combine", str(directory)], env=env, check=True)
        if args.group == "focused":
            report = subprocess.check_output([*coverage, "json", "-o", "-"], env=env)
            totals = json.loads(report)["totals"]
            covered, total = totals["covered_lines"], totals["num_statements"]
            percent = 100 * covered / total if total else 0
            print(
                f"Statement coverage {percent:.2f}% with {total - covered} missing lines"
            )
            if percent < 90:
                raise SystemExit("Focused tests must cover at least 90% of statements")
        data.replace(destination)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from error
