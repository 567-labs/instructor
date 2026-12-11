"""Public provider factories with and without their SDKs."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from typing import Any
from unittest.mock import patch

import pytest

import instructor.v2
from instructor import Mode, Provider
from instructor.v2.core.provider_specs import PROVIDER_SPECS
from tests.coverage.client_cleanup import clear_proxy_environment


@pytest.mark.parametrize(
    "spec", [s for s in PROVIDER_SPECS.values() if s.handler_module], ids=lambda spec: spec.provider.value
)
def test_provider_factory_and_handlers_are_importable(spec):
    assert importlib.util.find_spec(spec.handler_module)
    assert callable(getattr(instructor.v2, spec.from_function))


def test_every_factory_reports_missing_sdks_in_a_fresh_interpreter():
    # Exercise the same boundary as a clean wheel install, including in all-extras CI.
    program = """
import sys
from instructor.v2.core.provider_specs import FACTORIES
from tests.packaging.contract import missing_providers
for spec in FACTORIES.values():
    if spec.sdk_module:
        sys.modules[spec.sdk_module.split('.')[0]] = None
sys.modules['boto3'] = None
missing_providers()
"""
    subprocess.run([sys.executable, "-c", program], check=True, timeout=30)


# OpenAI-compatible providers that support string-based initialization
compat = pytest.mark.parametrize(
    "provider", [Provider.ANYSCALE, Provider.TOGETHER, Provider.DATABRICKS, Provider.DEEPSEEK], ids=lambda p: p.value
)


def _factory(provider: Provider):
    name = PROVIDER_SPECS[provider].from_function
    assert name is not None
    return getattr(instructor.v2, name)


@compat
@pytest.mark.parametrize(
    "options",
    [
        pytest.param({}, id="defaults"),
        pytest.param({"async_client": True}, id="async"),
        pytest.param({"api_key": "test-key", "base_url": "https://test.example.com", "timeout": 30}, id="kwargs"),
    ],
)
def test_string_based_initialization_delegates_to_from_provider(provider: Provider, options: dict[str, Any]) -> None:
    with patch("instructor.from_provider") as delegate:
        _factory(provider)("test-model", mode=Mode.TOOLS, **options)
    expected = {"mode": Mode.TOOLS, "async_client": False, **options}
    delegate.assert_called_once_with(f"{provider.value}/test-model", **expected)


@compat
def test_client_based_initialization_still_works(provider: Provider, monkeypatch: pytest.MonkeyPatch) -> None:
    import openai

    clear_proxy_environment(monkeypatch)
    with (
        openai.OpenAI(api_key="test-key") as client,
        patch("instructor.v2.providers.openai.client._from_openai_compat") as delegate,
    ):
        result = _factory(provider)(client, mode=Mode.TOOLS)
        assert result is delegate.return_value
        delegate.assert_called_once_with(client, provider=provider, mode=Mode.TOOLS, model=None)
