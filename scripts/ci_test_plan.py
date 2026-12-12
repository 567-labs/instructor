"""Select GitHub Actions test jobs from the files changed by a pull request."""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sqlite3
import subprocess
from collections.abc import Iterator, Mapping
from contextlib import closing
from dataclasses import dataclass
from itertools import chain
from pathlib import Path

from scripts.run_unit_tests import UNIT_GROUPS, group_for_path


# Planning runs before installation. Only key presence, never credentials, enters this process.
SDK_EXTRAS = {
    "openai": "openai",
    "anthropic": "anthropic",
    "google": "google-genai",
    "openrouter": "openai",
    "cerebras": "cerebras-cloud-sdk",
    "fireworks": "fireworks-ai",
    "perplexity": "openai",
    "deepseek": "openai",
    "together": "openai",
    **{p: p for p in ("cohere", "groq", "mistral", "writer", "xai")},
}
DECISIONS = ("openai", "openrouter", "typesafe")
CORE = set(SDK_EXTRAS)
LIVE_JOBS = CORE | {"decisions"}
SHARDS = set(UNIT_GROUPS)
VERSIONS = ["3.10", "3.11", "3.12", "3.13", "3.14", "3.15"]


@dataclass
class TestPlan:
    shards: set[str]
    live_jobs: set[str]

    def matrix(
        self, flags: Mapping[str, str]
    ) -> tuple[list[dict[str, str]], list[str]]:
        selected, skipped = [], []
        routes = [(p, SDK_EXTRAS[p]) for p in sorted(CORE & self.live_jobs)]
        if "decisions" in self.live_jobs:
            if flags.get("INSTRUCTOR_RUN_DECISIONS_LIVE") == "true":
                routes.extend((p, "decisions") for p in DECISIONS)
            else:
                skipped.append("Paid Decisions tests are disabled")
        for prefix, extra in routes:
            suite = "Decisions" if extra == "decisions" else "Core Provider Tests"
            label = {
                "openai": "OpenAI",
                "openrouter": "OpenRouter",
                "typesafe": "TypeSafe",
                "xai": "xAI",
            }.get(prefix, prefix.title())
            name = f"{suite} ({label})"
            key = prefix.upper() + "_API_KEY"
            if flags.get("HAS_" + key) == "true":
                selected.append(dict(name=name, prefix=prefix, extra=extra))
            else:
                skipped.append(f"{name} skipped because {key} is missing")
        return selected, skipped


def full_plan() -> TestPlan:
    return TestPlan(SHARDS.copy(), LIVE_JOBS.copy())


def select_tests(paths: list[str]) -> TestPlan:
    plan = TestPlan(set(), set())
    for path in chain(paths, _test_consumers(paths)):
        if (
            path.startswith(("docs/", "tests/docs/"))
            or path == "mkdocs.yml"
            or path.endswith(".md")
        ):
            continue
        if path.startswith("examples/"):
            # Example regression tests live in core and the separate documentation job.
            plan.shards.add("core")
            continue
        if path.startswith(("tests/llm/test_decisions/", "instructor/decisions/")):
            plan.live_jobs.add("decisions")
            if path.startswith("instructor/"):
                plan.shards.update(SHARDS)
            continue
        if path.startswith("tests/llm/"):
            plan.live_jobs.update(
                CORE if Path(path).name.startswith("test_") else LIVE_JOBS
            )
            continue
        if path.startswith("tests/"):
            if not re.fullmatch(r"test_.*\.py|.*_test\.py", Path(path).name):
                return full_plan()
            plan.shards.add(group_for_path(path))
            continue
        match = re.match(
            r"^instructor/(?:(?:v2/)?providers/([^/]+)/|batch/providers/([^/.]+)\.py$)",
            path,
        )
        prefix = (match[1] or match[2]) if match else ""
        family = "google" if prefix in ("genai", "gemini", "vertexai") else prefix
        if family not in CORE or family == "openai":
            return full_plan()
        plan.shards.update(SHARDS)
        plan.live_jobs.add(family)
    return plan


def _test_consumers(paths: list[str]) -> Iterator[str]:
    """Follow imports so each affected suite selects its own jobs."""
    seen = {Path(p) for p in paths if p.startswith("tests/") and p.endswith(".py")}
    names = {path.stem for path in seen}
    loaders = {
        "__import__",
        "import_module",
        "importorskip",
        "run_module",
        "run_path",
        "spec_from_file_location",
    }
    while names:
        pattern = re.compile(r"\b(?:" + "|".join(map(re.escape, names)) + r")\b")
        names.clear()
        for source in Path("tests").rglob("*.py"):
            if source in seen:
                continue
            text = source.read_text(encoding="utf-8")
            if not pattern.search(text):
                continue
            for node in ast.walk(ast.parse(text)):
                if isinstance(node, (ast.Import, ast.ImportFrom)) or (
                    isinstance(node, ast.Call)
                    and ast.unparse(node.func).split(".")[-1] in loaders
                ):
                    if pattern.search(ast.unparse(node)):
                        seen.add(source)
                        names.add(source.stem)
                        yield source.as_posix()
                        break


def verified_baseline(repository: str, sha: str) -> str:
    def read(endpoint: str):
        result = subprocess.run(
            ["gh", "api", "repos/" + repository + endpoint],
            check=True,
            capture_output=True,
            text=True,
            timeout=20,
        )
        return json.loads(result.stdout)

    try:
        runs = read(
            f"/actions/workflows/test.yml/runs?event=push&branch=main&head_sha={sha}&per_page=1"
        )["workflow_runs"]
        if not runs:
            return ""
        run = runs[0]
        if (
            run["status"] != "completed"
            or run["head_sha"] != sha
            or run["event"] != "push"
            or run["head_branch"] != "main"
            or run["head_repository"]["full_name"] != repository
        ):
            return ""
        run_id = str(run["id"])
        jobs = read(f"/actions/runs/{run_id}/jobs?per_page=100")["jobs"]
        if any(
            j["name"] == "Full Coverage (Python 3.11)" and j["conclusion"] == "success"
            for j in jobs
        ):
            return run_id
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
        pass
    return ""


def usable_coverage(path: Path) -> bool:
    try:
        with closing(
            sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        ) as database:
            return (
                database.execute("PRAGMA quick_check").fetchone() == ("ok",)
                and database.execute(
                    "SELECT value FROM meta WHERE key = 'has_arcs'"
                ).fetchone()
                == ("1",)
                and database.execute(
                    "SELECT 1 FROM arc JOIN file ON file.id = arc.file_id LIMIT 1"
                ).fetchone()
                is not None
            )
    except sqlite3.Error:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-coverage", type=Path)
    parser.add_argument("--changed-paths", nargs="+")
    args = parser.parse_args()
    if args.verify_coverage is not None:
        raise SystemExit(int(not usable_coverage(args.verify_coverage)))

    base = os.environ.get("CI_BASE_SHA", "")
    try:
        pull_request = (
            os.environ["GITHUB_EVENT_NAME"] == "pull_request"
            and re.fullmatch(r"[0-9a-f]{40}", base)
            and subprocess.check_output(
                ["git", "rev-parse", "HEAD^1"], text=True
            ).strip()
            == base
        )
    except (OSError, subprocess.SubprocessError):
        pull_request = False
    if args.changed_paths:
        changed = (
            not pull_request
            or subprocess.run(
                ["git", "diff", "--quiet", base, "HEAD", "--", *args.changed_paths]
            ).returncode
            != 0
        )
        with Path(os.environ["GITHUB_OUTPUT"]).open("a") as out:
            print(f"changed={str(changed).lower()}", file=out)
        return

    plan = full_plan()
    baseline = ""
    if pull_request:
        try:
            raw = subprocess.check_output(
                ["git", "diff", "--no-renames", "--name-only", "-z", base, "HEAD"]
            )
            paths = [os.fsdecode(p) for p in raw.split(b"\0") if p]
            plan = select_tests(paths)
            if plan.shards and plan.shards != SHARDS:
                baseline = verified_baseline(os.environ["GITHUB_REPOSITORY"], base)
        except (OSError, subprocess.SubprocessError, UnicodeError):
            plan = full_plan()

    reuse = sorted(SHARDS - plan.shards) if baseline else []
    selected, skipped = plan.matrix(os.environ)
    outputs = {
        "unit": str(bool(plan.shards)).lower(),
        "reuse": json.dumps(reuse),
        "baseline": baseline,
        "versions": json.dumps(VERSIONS if "focused" in plan.shards else ["3.11"]),
        "providers": json.dumps(selected),
    }
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as out:
        for key, value in outputs.items():
            print(f"{key}={value}", file=out)
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a") as out:
        fresh = SHARDS - set(reuse) if plan.shards else set()
        print("Unit groups to run:", ", ".join(sorted(fresh)) or "none", file=out)
        if reuse:
            print(
                f"Eligible for verified coverage reuse from main run {baseline}: {', '.join(reuse)}. A missing artifact runs its group.",
                file=out,
            )
        print(
            "Live jobs selected:",
            ", ".join(row["name"] for row in selected) or "none",
            file=out,
        )

        for reason in skipped:
            print("-", reason, file=out)


if __name__ == "__main__":
    main()
