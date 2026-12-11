"""Provider manifest invariants."""

from __future__ import annotations

from instructor import Mode, Provider
from instructor.v2.auto_client import _PROVIDER_BUILDERS, supported_providers
from instructor.v2.core.mode import DEPRECATED_TO_CORE
from instructor.v2.core.openai_endpoints import OPENAI_ENDPOINTS, endpoint_providers
from instructor.v2.core.provider_specs import ALIAS_TO_PROVIDER, PROVIDER_SPECS


def test_manifest_and_compatibility_queries_agree() -> None:
    assert set(supported_providers) == set(ALIAS_TO_PROVIDER) == set(_PROVIDER_BUILDERS)
    aliases = {
        Provider.GENERATIVE_AI: Provider.GENAI,
        Provider.AZURE_OPENAI: Provider.OPENAI,
        Provider.OLLAMA: Provider.OPENAI,
    }
    for p, spec in PROVIDER_SPECS.items():
        assert spec.canonical_provider is aliases.get(p, p)
    for mode in Mode:
        assert set(endpoint_providers(mode)) == {
            p for p in OPENAI_ENDPOINTS if mode in PROVIDER_SPECS[p].supported_modes
        }


def test_deprecated_modes_keep_canonical_mode_classification() -> None:
    tool_modes = Mode.tool_modes()
    json_modes = Mode.json_modes()

    for deprecated, canonical in DEPRECATED_TO_CORE.items():
        if canonical in tool_modes:
            assert deprecated in tool_modes
        if canonical in json_modes:
            assert deprecated in json_modes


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
