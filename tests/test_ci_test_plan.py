import json
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import pytest

from scripts import ci_test_plan as ci


class PlanCase(NamedTuple):
    paths: tuple[str, ...]
    shards: tuple[str, ...] = ()
    live: tuple[str, ...] = ()


CASES = {
    "docs": PlanCase(("docs/guide.md", "README.md", "tests/llm/README.md", "tests/docs/test_guide.py")),
    "examples": PlanCase(("examples/claim-extraction/run.py",), ("core",)),
    "core-unit": PlanCase(("tests/test_hooks.py",), ("core",)),
    "two-unit-groups": PlanCase(("tests/v2/test_parser.py", "tests/coverage/test_batch.py"), ("v2", "focused")),
    "paid-decisions": PlanCase(("tests/llm/test_decisions/test_live_decisions.py",), live=("decisions",)),
    "offline-decisions": PlanCase(("tests/v2/decisions/test_decisions.py",), ("focused",)),
    "decisions-runtime": PlanCase(("instructor/decisions/client.py",), tuple(ci.SHARDS), ("decisions",)),
    "shared-live-tests": PlanCase(("tests/llm/test_extraction.py",), live=tuple(ci.CORE)),
    "google-runtime": PlanCase(("instructor/v2/providers/genai/client.py",), tuple(ci.SHARDS), ("google",)),
    "router-runtime": PlanCase(("instructor/v2/providers/openrouter/client.py",), tuple(ci.SHARDS), ("openrouter",)),
}


@pytest.mark.parametrize("config", CASES.values(), ids=CASES.keys())
def test_selects_affected_suites(config: PlanCase) -> None:
    assert ci.select_tests(list(config.paths)) == ci.TestPlan(set(config.shards), set(config.live))


def test_matrix_uses_credential_flags_and_covers_all_documented_routes():
    from tests.llm.shared_config import DOCUMENTED

    assert set(DOCUMENTED) == ci.CORE
    assert not ci.full_plan().matrix({"OPENAI_API_KEY": "secret", "HAS_OPENAI_API_KEY": "false"})[0]


@pytest.mark.parametrize("branches", [False, True])
def test_full_coverage_requires_branch_data(tmp_path, branches):
    from coverage import CoverageData

    path = tmp_path / ".coverage"
    data = CoverageData(basename=str(path))
    if branches:
        data.add_arcs({"example.py": [(-1, 1), (1, -1)]})
    else:
        data.add_lines({"example.py": [1]})
    data.write()
    assert ci.usable_coverage(path) is branches


@pytest.mark.parametrize("provider", sorted(ci.CORE | {"typesafe"}))
@pytest.mark.parametrize("paid", [False, True])
def test_each_key_enables_only_its_provider(provider, paid):
    from tests.llm.shared_config import SPECS

    expected = [] if provider == "typesafe" else [(provider, SPECS[provider].extra)]
    if paid and provider in {"openai", "openrouter", "typesafe"}:
        expected.append((provider, "decisions"))
    flags = {f"HAS_{provider.upper()}_API_KEY": "true", "INSTRUCTOR_RUN_DECISIONS_LIVE": str(paid).lower()}
    rows, skipped = ci.full_plan().matrix(flags)
    assert [(r["prefix"], r["extra"]) for r in rows] == expected
    assert skipped


def test_live_model_overrides_keep_the_owners_and_suffixes(monkeypatch):
    from tests.llm.shared_config import model_for

    monkeypatch.setenv("GOOGLE_GENAI_MODEL", "gemini/Gemini-X")
    assert model_for("google") == "google/Gemini-X"
    assert model_for("vertexai") == "vertexai/Gemini-X"
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "MyDeployment")
    assert model_for("azure") == "azure/MyDeployment"
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "azure/MyDeployment")
    assert model_for("azure_openai") == "azure_openai/MyDeployment"
    for value in ("google/Gemini-X", "openrouter/google/Gemini-X"):
        monkeypatch.setenv("OPENROUTER_MODEL", value)
        assert model_for("openrouter") == "openrouter/google/Gemini-X"
    monkeypatch.setenv("OPENROUTER_DECISIONS_MODEL", "openrouter/typesafe/jev")
    assert model_for("openrouter", decisions=True) == "openrouter/typesafe/jev"


@pytest.mark.parametrize("provider,model_var", [("google", "GOOGLE_GENAI_MODEL"), ("openrouter", "OPENROUTER_MODEL")])
@pytest.mark.parametrize("key,model", [("", "model"), ("key", ""), ("invalid-but-present", "model")])
def test_model_gate_applies_only_to_broad_cases(monkeypatch, provider, model_var, key, model):
    from tests.live import missing

    monkeypatch.setenv("OPENAI_API_KEY", "wrong-provider")
    monkeypatch.setenv(f"{provider.upper()}_API_KEY", key)
    monkeypatch.setenv(model_var, model)
    assert (missing(provider, "documented", paid=False) is None) == bool(key)
    assert (missing(provider, "factory", paid=False) is None) == bool(key and model)


@pytest.mark.parametrize("provider", ["openai", "openrouter", "typesafe"])
@pytest.mark.parametrize("key", ["", "present"])
def test_decisions_requires_key_and_separate_opt_in(monkeypatch, provider, key):
    from tests.live import missing

    monkeypatch.setenv(f"{provider.upper()}_API_KEY", key)
    assert missing(provider, "decisions", paid=False)
    assert (missing(provider, "decisions", paid=True) is None) == bool(key)


@pytest.mark.parametrize(
    "path",
    ["instructor/v2/providers/openai/client.py", "tests/conftest.py", "uv.lock", "scripts/new_tool.py"],
    ids=["shared-openai-gateways", "shared-fixture", "dependencies", "unrecognized-path"],
)
def test_shared_inputs_run_all_suites(path: str) -> None:
    assert ci.select_tests([path]) == ci.full_plan()


@pytest.mark.parametrize(
    "statement",
    [
        "from tests.test_source import sample",
        "import_module('tests.test_source')",
        "runpy.run_path('tests/test_source.py')",
    ],
)
def test_imports_select_dependent_suites(tmp_path: Path, monkeypatch, statement: str) -> None:
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "tests"
    (root / "v2").mkdir(parents=True)
    (root / "llm").mkdir()
    paths = ["tests/test_source.py"]
    (root / "v2/test_consumer.py").write_text(statement)
    assert ci.select_tests(paths) == ci.TestPlan({"core", "v2"}, set())
    (root / "llm/test_live.py").write_text("from tests.v2 import test_consumer")
    assert ci.select_tests(paths) == ci.TestPlan({"core", "v2"}, ci.CORE)
    (root / "conftest.py").write_text("from tests.llm import test_live")
    assert ci.select_tests(paths) == ci.full_plan()


@pytest.mark.parametrize(
    ("overrides", "coverage", "expected"),
    [
        pytest.param({}, "success", "42", id="completed-base-with-provider-failure"),
        pytest.param({"head_sha": "different"}, "success", "", id="different-commit"),
        pytest.param({}, "failure", "", id="failed-coverage"),
        pytest.param({"event": "pull_request"}, "success", "", id="pull-request"),
        pytest.param({"status": "in_progress"}, "success", "", id="unfinished-run"),
        pytest.param({"head_branch": "feature"}, "success", "", id="different-branch"),
        pytest.param({"head_repository": {"full_name": "fork/repo"}}, "success", "", id="different-repository"),
    ],
)
def test_baseline_requires_success_on_the_exact_base(monkeypatch, overrides, coverage, expected):
    run = {
        "id": 42,
        "head_sha": "base",
        "event": "push",
        "status": "completed",
        "conclusion": "failure",
        "head_branch": "main",
        "head_repository": {"full_name": "owner/repo"},
        **overrides,
    }

    def api(command, **_kwargs):
        if "/jobs?" in command[-1]:
            response = {"jobs": [{"name": "Full Coverage (Python 3.11)", "conclusion": coverage}]}
        else:
            # GitHub omits this concluded failed run when filtering by status=completed.
            response = {"workflow_runs": [] if "status=completed" in command[-1] else [run]}
        return SimpleNamespace(stdout=json.dumps(response))

    monkeypatch.setattr(ci.subprocess, "run", api)
    assert ci.verified_baseline("owner/repo", "base") == expected
