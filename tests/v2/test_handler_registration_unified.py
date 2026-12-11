"""Unified parametrized tests for handler registration across all providers.

These tests verify handler registration, inheritance, and common patterns
without requiring API keys.
"""

from __future__ import annotations

import pytest

from instructor import Mode, Provider
from instructor.v2.core.provider_specs import PROVIDER_SPECS
from instructor.v2.core.registry import mode_registry, normalize_mode
from tests.v2.provider_matrix import registered_pairs

# Test the public registry as observed, independently of the declared modes.
REGISTERED = registered_pairs()
PROVIDERS = sorted({provider for provider, _ in REGISTERED}, key=lambda p: p.value)
by_provider = pytest.mark.parametrize("provider", PROVIDERS, ids=lambda p: p.value)


@pytest.mark.parametrize("provider,mode", [pytest.param(p, m, id=f"{p.value}-{m.value}") for p, m in REGISTERED])
def test_handlers_have_all_methods(provider: Provider, mode: Mode) -> None:
    assert normalize_mode(provider, mode) is mode
    assert mode_registry.is_registered(provider, mode)
    assert (provider, mode) in mode_registry.list_modes()
    assert mode in mode_registry.get_modes_for_provider(provider)
    assert provider in mode_registry.get_providers_for_mode(mode)
    with pytest.raises(ValueError, match="Invalid handler_type"):
        mode_registry.get_handler(provider, mode, "invalid_type")
    handlers = mode_registry.get_handlers(provider, mode)
    owner = mode_registry.get_handler_class(provider, mode)
    assert getattr(owner, "mode", None) is mode
    assert callable(handlers.request_handler)
    assert callable(handlers.reask_handler)
    assert callable(handlers.response_parser)


@by_provider
def test_registration_and_lookup_match_the_complete_manifest(provider: Provider):
    spec = PROVIDER_SPECS[provider]
    supported = set(spec.supported_modes)
    assert set(mode_registry.get_modes_for_provider(provider)) == supported
    for old, current in spec.legacy_modes.items():
        assert old is not current and normalize_mode(provider, old) is current
        assert mode_registry.is_registered(provider, old)
    rejected = set(spec.unsupported_modes) | ({Mode.PARALLEL_TOOLS, Mode.RESPONSES_TOOLS} - supported)
    for mode in rejected:
        assert not mode_registry.is_registered(provider, mode)
        with pytest.raises(KeyError, match="not registered"):
            mode_registry.get_handlers(provider, mode)


@pytest.mark.parametrize("provider", [Provider.GROQ, Provider.FIREWORKS, Provider.CEREBRAS], ids=lambda p: p.value)
@pytest.mark.parametrize("mode", [Mode.TOOLS, Mode.MD_JSON], ids=lambda m: m.name)
def test_alias_uses_openai_handlers(provider: Provider, mode: Mode) -> None:
    assert mode_registry.is_registered(provider, mode)
    handlers = mode_registry.get_handlers(provider, mode)
    openai = mode_registry.get_handlers(Provider.OPENAI, mode)
    assert handlers.request_handler == openai.request_handler
    assert handlers.response_parser == openai.response_parser
