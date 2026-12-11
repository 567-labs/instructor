"""Enumerate live contracts without importing SDKs or inspecting credentials."""

import os

import pytest

from instructor import Mode, Provider
from instructor.models import _EXAMPLES
from instructor.v2.core.provider_specs import PROVIDER_SPECS

# Native union, enum and raw responses depend on the model as well as the
# adapter. Expand these live cases when the selected model supports them.
_TYPED = {Provider.OPENAI, Provider.ANTHROPIC}
_FEATURES = {"typed": _TYPED, "raw": _TYPED | {Provider.GENAI, Provider.COHERE, Provider.XAI, Provider.OPENROUTER}}
# Bedrock and Azure need account-specific configuration. To limit paid calls,
# Groq has a documented-model check and optional factory and mode tests.
_SEPARATE = {Provider.BEDROCK, Provider.AZURE_OPENAI, Provider.GROQ}
MODEL_ENV = {
    "google": "GOOGLE_GENAI_MODEL",
    "openrouter": "OPENROUTER_MODEL",
    "azure_openai": "AZURE_OPENAI_DEPLOYMENT",
}


def model_for(prefix: str) -> str:
    """Accept an optional outer prefix. Keep slashes and case in the model ID."""
    catalog = {"vertexai": "google", "azure": "azure_openai"}.get(prefix, prefix)
    setting = MODEL_ENV.get(catalog)
    model = (os.getenv(setting) if setting else None) or _EXAMPLES[catalog]
    owner, sep, suffix = model.partition("/")
    aliases = {"google", "gemini", "vertexai"} if catalog == "google" else {prefix, catalog}
    return prefix + "/" + (suffix if sep and owner.lower() in aliases else model)


def _cases(feature: str | None):
    for provider, spec in PROVIDER_SPECS.items():
        if provider in _SEPARATE:
            continue
        if not spec.basic_modes and provider not in {Provider.PERPLEXITY, Provider.OPENROUTER}:
            continue
        prefix = spec.aliases[0]
        model = model_for(prefix)
        # Google's native JSON complements the documented-model TOOLS test.
        mode = Mode.JSON if provider is Provider.GENAI else spec.default_mode(model.partition("/")[2])
        marks = []
        if feature and provider not in _FEATURES[feature]:
            marks.append(pytest.mark.skip(reason=f"Live {feature} is not enabled for {prefix}"))
        yield pytest.param((model, mode), id=prefix, marks=marks)


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    if "provider_config" in metafunc.fixturenames:
        marker = metafunc.definition.get_closest_marker("llm")
        feature = marker.kwargs.get("feature") if marker else None
        metafunc.parametrize("provider_config", list(_cases(feature)))
