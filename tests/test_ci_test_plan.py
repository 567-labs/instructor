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
    providers: tuple[str, ...] = ()


CASES = {
    "docs": PlanCase(("docs/guide.md", "README.md", "tests/docs/test_guide.py")),
    "examples": PlanCase(("examples/claim-extraction/run.py", "docs/guide.md"), ("core",)),
    "example-and-live": PlanCase(
        ("examples/demo.py", "tests/llm/test_writer/test_tools.py"), ("core",), providers=("Writer",)
    ),
    "core-unit": PlanCase(("tests/test_hooks.py",), ("core",)),
    "two-unit-groups": PlanCase(("tests/v2/test_parser.py", "tests/coverage/test_batch.py"), ("v2", "focused")),
    "mixed-provider-modes": PlanCase(("tests/v2/test_provider_modes.py",), ("v2",), tuple(ci.CORE_JOBS)),
    "mixed-auto-client": PlanCase(("tests/providers/test_auto_client.py",), ("core",), ("auto-client-test",)),
    "paid-decisions": PlanCase(("tests/llm/test_decisions/test_live_decisions.py",), live=("decisions-live",)),
    "offline-decisions": PlanCase(("tests/v2/decisions/test_decisions.py",), ("focused",)),
    "decisions-runtime": PlanCase(("instructor/decisions/client.py",), tuple(ci.SHARDS), ("decisions-live",)),
    "documented-models": PlanCase(("tests/llm/test_current_doc_models.py",), live=tuple(ci.CORE_JOBS)),
    "one-live-provider": PlanCase(("tests/llm/test_anthropic/test_tools.py",), providers=("Anthropic",)),
    "shared-live-tests": PlanCase(("tests/llm/test_core_providers/test_client.py",), live=tuple(ci.CORE_JOBS)),
    "google-runtime": PlanCase(
        ("instructor/v2/providers/genai/client.py",),
        tuple(ci.SHARDS),
        ("core-google", "auto-client-test"),
        ("Google GenAI",),
    ),
    "router-runtime": PlanCase(
        ("instructor/v2/providers/openrouter/client.py",), tuple(ci.SHARDS), ("core-openrouter",)
    ),
}


@pytest.mark.parametrize("config", CASES.values(), ids=CASES.keys())
def test_selects_affected_suites(config: PlanCase) -> None:
    assert ci.select_tests(list(config.paths)) == ci.TestPlan(
        set(config.shards), set(config.live), set(config.providers)
    )


def test_shared_runners_select_only_configured_providers_and_their_sdks():
    from instructor.v2.core.provider_specs import ALIAS_TO_PROVIDER, PROVIDER_SPECS

    empty = {"core": "", "docs": "", "extras": ""}
    for group in ("other", "auto"):
        assert ci.live_selection(group, {"OPENAI_API_KEY": "secret", "HAS_OPENAI_API_KEY": "false"}) == empty
        for prefix, provider in ALIAS_TO_PROVIDER.items():
            result = ci.live_selection(group, {f"HAS_{prefix.upper()}_API_KEY": "true"})
            if result != empty:
                assert result["extras"] == PROVIDER_SPECS[provider].extra
                assert result["core"] or result["docs"]
    flags = {"HAS_OPENROUTER_API_KEY": "true", "HAS_DEEPSEEK_API_KEY": "true"}
    assert ci.live_selection("decisions", flags) == {
        "core": "llm(provider='openrouter')",
        "docs": "",
        "extras": "decisions",
    }
    assert ci.live_selection("other", flags) == {"core": "", "docs": "llm(provider='deepseek')", "extras": "openai"}
    rows = ci.full_plan().matrix()
    assert len(rows) == len({row["name"] for row in rows})
    for row in rows:
        assert row["extra"] == PROVIDER_SPECS[ALIAS_TO_PROVIDER[row["prefix"]]].extra
    assert {row["prefix"] for row in rows if not row["test_path"]} == {"google", "openai", "anthropic", "openrouter"}
    assert ci.select_tests(["tests/llm/test_current_doc_models.py"]).matrix() == [r for r in rows if not r["test_path"]]


def test_live_model_overrides_keep_the_owners_and_suffixes(monkeypatch):
    from tests.llm.shared_config import model_for

    monkeypatch.setenv("GOOGLE_GENAI_MODEL", "gemini/Gemini-X")
    assert model_for("google") == "google/Gemini-X"
    assert model_for("vertexai") == "vertexai/Gemini-X"
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "MyDeployment")
    assert model_for("azure") == "azure/MyDeployment"
    for value in ("google/Gemini-X", "openrouter/google/Gemini-X"):
        monkeypatch.setenv("OPENROUTER_MODEL", value)
        assert model_for("openrouter") == "openrouter/google/Gemini-X"


def check_gate(suite, prefix, params, *, run, paid=False):
    from unittest.mock import Mock

    from tests.live import mark_live

    item = Mock(spec=pytest.Item, callspec=SimpleNamespace(params=params), config=Mock())
    item.iter_markers.return_value = []
    item.config.getoption.return_value = paid
    mark_live(item, suite)
    marks = [call.args[0] for call in item.add_marker.call_args_list]
    assert marks[0].kwargs == {"provider": prefix}
    assert [m.name for m in marks] == (["llm"] if run else ["llm", "skip"])


@pytest.mark.parametrize("provider,model_var", [("google", "GOOGLE_GENAI_MODEL"), ("openrouter", "OPENROUTER_MODEL")])
@pytest.mark.parametrize("key,model", [("", "model"), ("key", ""), ("invalid-but-present", "model")])
def test_model_gate_applies_only_to_broad_cases(monkeypatch, provider, model_var, key, model):
    monkeypatch.setenv("INSTRUCTOR_ENV", "CI")
    monkeypatch.setenv("GOOGLE_API_KEY", "wrong-provider")
    monkeypatch.setenv(f"{provider.upper()}_API_KEY", key)
    monkeypatch.setenv(model_var, model)
    route = f"{provider}/google/Model"
    check_gate("core_providers", provider, {"provider_config": (route,)}, run=bool(key and model))
    check_gate("provider_modes", provider, {"provider": provider}, run=bool(key and model))
    check_gate("current_doc_models.py", provider, {"model": route}, run=bool(key))


@pytest.mark.parametrize("provider", ["openai", "openrouter", "typesafe"])
def test_decisions_requires_key_and_separate_opt_in(monkeypatch, provider):
    monkeypatch.setenv("INSTRUCTOR_ENV", "CI")
    for key in ("", "present"):
        monkeypatch.setenv(f"{provider.upper()}_API_KEY", key)
        for paid in (False, True):
            check_gate("decisions", provider, {"decisions_provider": (provider,)}, run=bool(key and paid), paid=paid)


@pytest.mark.parametrize(
    "path",
    ["instructor/v2/providers/openai/client.py", "tests/conftest.py", "uv.lock", "scripts/new_tool.py"],
    ids=["shared-openai-gateways", "shared-fixture", "dependencies", "unrecognized-path"],
)
def test_shared_inputs_run_all_suites(path: str) -> None:
    assert ci.select_tests([path]) == ci.full_plan()


@pytest.mark.parametrize(
    ("source", "consumer"),
    [
        ("tests/test_source.py", "tests/conftest.py"),
        ("tests/test_source.py", "tests/v2/test_consumer.py"),
        ("tests/llm/test_openai/provider_case.py", "tests/test_shared_runtime.py"),
    ],
    ids=["shared-fixture", "another-shard", "live-helper-used-by-unit"],
)
def test_cross_suite_import_disables_reuse(tmp_path: Path, source: str, consumer: str) -> None:
    path = tmp_path / consumer
    path.parent.mkdir(parents=True)
    path.write_text(f"from {source.removesuffix('.py').replace('/', '.')} import sample")
    assert ci.shared_test_dependency([source], tmp_path)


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
