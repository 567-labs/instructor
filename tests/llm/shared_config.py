"""Candidates for the core provider matrix. Collection must never start an SDK."""

import os

import pytest

from instructor import Mode, Provider
from instructor._optional import _available
from instructor.models import _EXAMPLES
from instructor.v2.core.provider_specs import PROVIDER_SPECS

GOOGLE_GENAI_MODEL = os.getenv("GOOGLE_GENAI_MODEL", "")


def credential(provider: Provider) -> str:
    if provider is Provider.BEDROCK:
        return "AWS_ACCESS_KEY_ID"
    prefix = "google" if provider is Provider.GENAI else provider.value
    return f"{prefix.upper()}_API_KEY"


# Current model and mode defaults come from the same registry as the guides.
PROVIDER_CONFIGS = [
    (
        GOOGLE_GENAI_MODEL if p is Provider.GENAI else _EXAMPLES[p.value],
        Mode.JSON if p is Provider.GENAI else spec.supported_modes[0],
        credential(p),
        spec.sdk_module,
    )
    for p, spec in PROVIDER_SPECS.items()
    if (spec.basic_modes and p not in (Provider.BEDROCK, Provider.AZURE_OPENAI, Provider.GROQ))
    or p is Provider.PERPLEXITY
]


def get_available_providers() -> list[tuple[str, Mode]]:
    return [(model, mode) for model, mode, key, sdk in PROVIDER_CONFIGS if model and os.getenv(key) and _available(sdk)]


def pytest_generate_tests(metafunc):
    if "provider_config" in metafunc.fixturenames:
        available = get_available_providers()
        if not available:
            pytest.skip("No providers available (missing API keys or packages)")
        ids = [model.partition("/")[0] for model, _ in available]
        metafunc.parametrize("provider_config", available, ids=ids)
