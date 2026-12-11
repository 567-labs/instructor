"""Identify live cases and skip missing configuration before any fixture runs."""

import os

import pytest

from instructor.v2.core.provider_specs import ALIAS_TO_PROVIDER, PROVIDER_SPECS
from tests.llm.shared_config import MODEL_ENV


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
    params = getattr(getattr(item, "callspec", None), "params", {})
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
