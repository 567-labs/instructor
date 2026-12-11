"""Identify live cases and skip missing configuration before any fixture runs."""

import os
from typing import Any

import pytest

from instructor.v2.core.provider_specs import ALIAS_TO_PROVIDER, PROVIDER_SPECS
from tests.llm.shared_config import MODEL_ENV


def _params(item: pytest.Item) -> dict[str, Any]:
    return getattr(getattr(item, "callspec", None), "params", {})


def _contracts(prefix: str, decisions: bool) -> set[str]:
    if decisions:
        return {"sync", "async"}
    # An empty path selects a primary provider's shared matrix. Other jobs select a suite.
    if os.getenv("PROVIDER_TEST_PATH") != "":
        return {"any"}
    model = MODEL_ENV.get(prefix)
    if model and not (os.getenv(model) or os.getenv(f"HAS_{model}") == "true"):
        return {"documented"}
    return {"documented", "sync", "async"}


class LiveChecks:
    """Require the selected CI contracts before any paid call, including with xdist."""

    def __init__(self, selection: str, *, decisions: bool):
        names = (part.removeprefix("llm(provider='").removesuffix("')") for part in selection.split(" or "))
        self.required = {name: _contracts(name, decisions) for name in names}
        self.skips: set[str] = set()

    @pytest.hookimpl(tryfirst=True)
    def pytest_collection_finish(self, session: pytest.Session) -> None:
        def reject(reason: str) -> None:
            if not hasattr(session.config, "workerinput"):
                raise pytest.UsageError(reason)
            # Tell xdist why the worker stopped before it can schedule a paid request.
            session.items.clear()
            session.shouldstop = reason

        missing = {name: contracts.copy() for name, contracts in self.required.items()}
        for item in session.items:
            if item.get_closest_marker("skip"):
                continue
            tags = {key: value for mark in item.iter_markers("llm") for key, value in mark.kwargs.items()}
            name, contract = tags.get("provider"), tags.get("contract")
            if name not in missing or (self.required[name] == {"documented"} and contract != "documented"):
                return reject(f"Unselected live case: {item.nodeid}")
            if contract == "factory":
                asynchronous = _params(item).get("asynchronous")
                if not isinstance(asynchronous, bool):
                    return reject(f"Factory case needs the asynchronous fixture: {item.nodeid}")
                contract = "async" if asynchronous else "sync"
            missing[name].difference_update(("any", contract))
            item.user_properties.extend([("live_provider", name), ("live_contract", contract or "any")])
        if any(missing.values()):
            reject(f"No runnable cases for {missing}")

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        tags = dict(report.user_properties)
        if isinstance(name := tags.get("live_provider"), str):
            if report.when == "call" and report.passed:
                self.required[name].difference_update(("any", tags["live_contract"]))
            if report.skipped:
                self.skips.add(report.nodeid)

    @pytest.hookimpl(trylast=True)
    def pytest_sessionfinish(self, session: pytest.Session, exitstatus: int) -> None:
        if exitstatus or session.config.option.collectonly or hasattr(session.config, "workerinput"):
            return
        if self.skips:
            pytest.exit(f"Configured live cases skipped at runtime: {sorted(self.skips)}", pytest.ExitCode.USAGE_ERROR)
        if any(self.required.values()):
            pytest.exit(f"No passing cases for {self.required}", pytest.ExitCode.USAGE_ERROR)


def requirements(prefix: str, *, core: bool) -> tuple[str, ...]:
    if prefix == "vertexai":
        return "GOOGLE_CLOUD_PROJECT", "GOOGLE_APPLICATION_CREDENTIALS"
    if prefix == "bedrock":
        return ("AWS_PROFILE",) if os.getenv("AWS_PROFILE") else ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY")
    if prefix == "azure_openai":
        key = "AZURE_OPENAI_AD_TOKEN" if os.getenv("AZURE_OPENAI_AD_TOKEN") else "AZURE_OPENAI_API_KEY"
        return key, "AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_DEPLOYMENT"
    model = MODEL_ENV.get(prefix)
    key = f"{prefix.upper()}_API_KEY"
    return (key, model) if core and model else (key,)


def provider_for(item: pytest.Item, suite: str) -> str:
    params = _params(item)
    if "decisions_provider" in params:
        return params["decisions_provider"][0]
    fallback = next((m.kwargs["provider"] for m in item.iter_markers("llm") if "provider" in m.kwargs), suite)
    provider = params.get("provider", fallback)
    if "provider_config" in params:
        provider = params["provider_config"][0]
    elif suite == "current_doc_models.py":
        provider = params["model"]
    elif "vertex" in getattr(item, "fixturenames", ()):
        provider = "vertexai"
    prefix = getattr(provider, "value", provider).partition("/")[0]
    return {"genai": "google", "azure": "azure_openai"}.get(prefix, prefix)


def mark_live(item: pytest.Item, suite: str) -> None:
    prefix = provider_for(item, suite)
    item.add_marker(pytest.mark.llm(provider=prefix))
    if suite == "decisions" and not item.config.getoption("run_decisions_live"):
        item.add_marker(pytest.mark.skip(reason="Live Decisions calls require --run-decisions-live"))
        return
    if prefix not in ALIAS_TO_PROVIDER and (suite, prefix) != ("decisions", "typesafe"):
        raise pytest.UsageError(f"Declare @pytest.mark.llm(provider=...) for {item.nodeid}")
    for key in requirements(prefix, core=suite in {"core_providers", "provider_modes", "genai"}):
        if not os.getenv(key):
            item.add_marker(pytest.mark.skip(reason=f"{key} is not configured"))
            return
    if not (os.getenv("CI") or os.getenv("INSTRUCTOR_ENV") == "CI"):
        from instructor._optional import _available

        sdk = "httpx" if suite == "decisions" else PROVIDER_SPECS[ALIAS_TO_PROVIDER[prefix]].sdk_module
        for package in (sdk, "anthropic") if suite == "bedrock" else (sdk,):
            if not _available(package):
                item.add_marker(pytest.mark.skip(reason=f"{package} package is not installed"))
