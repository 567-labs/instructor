"""Public provider factories with and without their SDKs."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from typing import Any
from unittest.mock import patch

import pytest
from hypothesis import given, settings, strategies as st

import instructor.v2
from instructor import Mode, Provider
from instructor.v2.core.provider_specs import PROVIDER_SPECS


@pytest.mark.parametrize(
    "spec", [s for s in PROVIDER_SPECS.values() if s.handler_module], ids=lambda spec: spec.provider.value
)
def test_provider_factory_and_handlers_are_importable(spec):
    assert importlib.util.find_spec(spec.handler_module)
    factory = spec.from_function or PROVIDER_SPECS[spec.canonical_provider].from_function
    assert factory and callable(getattr(instructor.v2, factory))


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
def test_client_based_initialization_still_works(provider: Provider) -> None:
    import openai

    with (
        openai.OpenAI(api_key="test-key") as client,
        patch("instructor.v2.providers.openai.client._from_openai_compat") as delegate,
    ):
        result = _factory(provider)(client, mode=Mode.TOOLS)
        assert result is delegate.return_value
        delegate.assert_called_once_with(client, provider=provider, mode=Mode.TOOLS, model=None)


@settings(max_examples=12)
@given(reasoning=st.text())
def test_deepseek_preserves_thinking_on_a_tool_retry(reasoning: str) -> None:
    import json

    from instructor import from_provider
    from tests import openai_http as http
    from tests._models import turn
    from tests.coverage._openai import chat_completion, tool_call
    from tests.v2._answers import Value

    requests = []

    def send(request):
        body = json.loads(request.content)
        requests.append(body)
        name = body["tools"][0]["function"]["name"]
        call = tool_call(name, {"value": "invalid" if len(requests) == 1 else 7})
        raw = chat_completion(tool_calls=[call]).model_dump(exclude_none=True)
        raw["choices"][0]["message"]["reasoning_content"] = reasoning
        return http.Response(200, json=raw)

    with http.Client(transport=http.MockTransport(send), trust_env=False) as transport:
        client = from_provider("deepseek/deepseek-flash", api_key="local", http_client=transport)
        messages = turn("Extract 7")
        assert client.create(response_model=Value, messages=messages).value == 7
        first, corrected = requests
        assert first["tool_choice"] == corrected["tool_choice"] == "auto"
        assistant, feedback = corrected["messages"][-2:]
        assert assistant["reasoning_content"] == reasoning
        assert feedback["tool_call_id"] == assistant["tool_calls"][0]["id"]
        assert first["messages"] == messages
        disabled = {"thinking": {"type": "disabled"}}
        client.create(response_model=Value, messages=messages, extra_body=disabled)
        client.create(response_model=Value, messages=messages, extra_body=disabled, tool_choice="required")
        assert requests[-2]["tool_choice"]["function"]["name"] == "Value"
        assert requests[-1]["tool_choice"] == "required"
