"""Provider manifest invariants."""

from __future__ import annotations

from typing import Literal

import pytest

from instructor import Mode, Provider
from instructor.v2.auto_client import supported_providers
from instructor.v2.core.mode import DEPRECATED_TO_CORE
from instructor.v2.core.openai_endpoints import OPENAI_ENDPOINTS, endpoint_providers
from instructor.v2.core.provider_specs import ALIAS_TO_PROVIDER, PROVIDER_SPECS
from instructor.v2.core.registry import mode_registry, normalize_mode
from tests.v2._modes import mode_warning


def test_manifest_and_compatibility_queries_agree() -> None:
    assert PROVIDER_SPECS[Provider.ANTHROPIC].legacy_modes[Mode.ANTHROPIC_REASONING_TOOLS] is Mode.TOOLS
    assert set(supported_providers) == set(ALIAS_TO_PROVIDER)
    assert len(ALIAS_TO_PROVIDER) == sum(len(spec.aliases) for spec in PROVIDER_SPECS.values())
    declared = {(p, m) for p, spec in PROVIDER_SPECS.items() for m in spec.supported_modes}
    assert set(mode_registry.list_modes()) == declared
    with pytest.raises(ValueError, match="Invalid handler_type"):
        mode_registry.get_handler(Provider.OPENAI, Mode.TOOLS, "invalid_type")
    for mode in Mode:
        assert set(endpoint_providers(mode)) == {
            p for p in OPENAI_ENDPOINTS if mode in PROVIDER_SPECS[p].supported_modes
        }


def test_chat_compatibility_lists_include_specialized_gateways():
    from instructor.v2.providers.openai.handlers import (
        OPENAI_COMPAT_PROVIDERS,
        OPENAI_JSON_SCHEMA_PROVIDERS,
        OPENAI_PARALLEL_TOOL_PROVIDERS,
    )

    assert {Provider.OPENAI, Provider.DEEPSEEK, Provider.OPENROUTER} <= set(OPENAI_PARALLEL_TOOL_PROVIDERS)
    assert set(OPENAI_JSON_SCHEMA_PROVIDERS) == set(OPENAI_COMPAT_PROVIDERS)


@pytest.mark.parametrize("provider", PROVIDER_SPECS, ids=lambda p: p.value)
def test_supported_and_rejected_modes(provider: Provider):
    spec = PROVIDER_SPECS[provider]
    aliases = {
        Provider.GENERATIVE_AI: Provider.GENAI,
        Provider.GEMINI: Provider.GENAI,
        Provider.VERTEXAI: Provider.GENAI,
        Provider.AZURE_OPENAI: Provider.OPENAI,
        Provider.OLLAMA: Provider.OPENAI,
    }
    assert spec.provider is provider and spec.canonical_provider is aliases.get(provider, provider)
    for model in ("custom/id", "claude", "llama3.2"):
        assert mode_registry.is_registered(spec.client_provider, spec.default_mode(model))
    supported = set(spec.supported_modes)
    assert set(mode_registry.get_modes_for_provider(provider)) == supported
    if not supported:
        assert spec.client_provider is not provider
        return
    for old, current in spec.legacy_modes.items():
        assert old is not current
        with mode_warning(old):
            assert normalize_mode(provider, old) is current
            assert mode_registry.is_registered(provider, old)
            assert mode_registry.get_handlers(provider, old) is mode_registry.get_handlers(provider, current)
    for mode in set(spec.unsupported_modes) | ({Mode.PARALLEL_TOOLS, Mode.RESPONSES_TOOLS} - supported):
        assert not mode_registry.is_registered(provider, mode)
        with pytest.raises(KeyError, match="not registered"):
            mode_registry.get_handlers(provider, mode)


@pytest.mark.filterwarnings("error::DeprecationWarning")
def test_warning_as_error_never_marks_a_deprecated_mode_as_reported(monkeypatch):
    monkeypatch.setattr("instructor.v2.core.mode._deprecated_modes_warned", set())
    for _ in range(2):
        with pytest.raises(DeprecationWarning, match="Use Mode.TOOLS"):
            normalize_mode(Provider.OPENAI, Mode.FUNCTIONS)


def test_deprecated_modes_keep_canonical_mode_classification() -> None:
    for modes in (Mode.tool_modes(), Mode.json_modes()):
        aliases = {old for old, current in DEPRECATED_TO_CORE.items() if current in modes}
        assert aliases <= modes


def test_json_routes_do_not_depend_on_import_order() -> None:
    import subprocess
    import sys

    # A warmed registry would hide missing declarations during test collection.
    script = """
from instructor.v2 import Provider, Mode, mode_registry as registry

before = registry.list_modes()
for p in (Provider.GROQ, Provider.FIREWORKS, Provider.CEREBRAS, Provider.OPENROUTER):
    assert (p, Mode.JSON) in before
    assert registry.get_handler_class(p, Mode.JSON).__name__ == "OpenAIJSONHandler"
assert registry.list_modes() == before
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=30)


@pytest.mark.parametrize("models", [Literal["anthropic/other"], Literal["openai/"], Literal["openai/conflict"]])
def test_model_rules_reject_misassigned_or_ambiguous_routes(models):
    from instructor.models import _policies

    with pytest.raises(ValueError, match="model rule"):
        _policies("openai", {"tools": Literal["openai/conflict"], "text": models})
