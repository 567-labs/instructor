from __future__ import annotations

from typing import Any
from unittest.mock import patch

import openai
import pytest
from hypothesis import given, settings, strategies as st
from pydantic import BaseModel

import instructor
from instructor import Mode, Provider
from instructor.v2.core.errors import ConfigurationError, ModeError
from instructor.v2.core.providers import get_provider
from instructor.v2.core.registry import mode_registry
from tests._http_server import QuietHandler, serve
from tests._models import turn
from tests.coverage._openai import chat_completion, tool_call
from tests.coverage._streams import resolve
from tests.v2._modes import mode_warning

CASES = [
    ("zhipuai", "open.bigmodel.cn", "ZHIPUAI_API_KEY", Mode.TOOLS),
    ("zai", "api.z.ai", "ZAI_API_KEY", Mode.TOOLS),
    ("hubris", "api.hubris.pro", "HUBRIS_API_KEY", Mode.TOOLS),
    ("atlascloud", "api.atlascloud.ai", "ATLASCLOUD_API_KEY", Mode.TOOLS),
    ("requesty", "router.requesty.ai", "REQUESTY_API_KEY", Mode.TOOLS),
    ("sarvam", "api.sarvam.ai", "SARVAM_API_KEY", Mode.MD_JSON),
    ("orcarouter", "api.orcarouter.ai", "ORCAROUTER_API_KEY", Mode.TOOLS),
    ("minimax", "api.minimax.io", "MINIMAX_API_KEY", Mode.TOOLS),
    ("manifest", "app.manifest.build", "MANIFEST_API_KEY", Mode.TOOLS),
]


def test_each_gateway_has_an_independent_host_and_credential_case():
    from instructor.v2.core.openai_endpoints import OPENAI_ENDPOINTS

    assert sorted(row[0] for row in CASES) == sorted(p.value for p in OPENAI_ENDPOINTS)


def test_hubris_legacy_url_is_identified_without_rewriting_it():
    url = "https://api.hubris.pw/v1"
    assert get_provider(url) is Provider.HUBRIS
    assert get_provider("https://api.hubris.pw.example.invalid/v1") is Provider.UNKNOWN
    sdk = instructor.from_provider("hubris/org/model", base_url=url, api_key="fixture").client
    assert isinstance(sdk, openai.OpenAI)
    with sdk:
        assert str(sdk.base_url).rstrip("/") == url


class Contact(BaseModel):
    name: str


@pytest.fixture(scope="module")
def wire_server():
    received: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    class Handler(QuietHandler):
        def do_POST(self) -> None:
            payload = self.read_json()
            received.append((self.path, {k.lower(): v for k, v in self.headers.items()}, payload))
            arguments = '{"name":"Ada"}'
            calls = [tool_call("Contact", arguments, "call-1")] if "tools" in payload else None
            response = chat_completion(content=f"```json\n{arguments}\n```", tool_calls=calls, finish_reason="stop")
            response.model = payload["model"]
            self.send_json(response.model_dump(mode="json"))

    with serve(Handler) as url:
        yield url + "/v1", received


@pytest.mark.parametrize(("name", "host", "key", "default"), CASES)
def test_provider_default_and_exact_host(
    monkeypatch: pytest.MonkeyPatch, name: str, host: str, key: str, default: Mode
) -> None:
    monkeypatch.setenv(key, "gateway-test")
    client = instructor.from_provider(name + "/org/model")
    assert isinstance(client.client, openai.OpenAI)
    with client.client:
        assert client.provider == Provider(name)
        assert client.mode == default
        assert client.client.base_url.host == host
        assert get_provider(str(client.client.base_url)) == Provider(name)
        assert get_provider("https://" + host + ".example.invalid/v1") == Provider.UNKNOWN
        assert get_provider("https://example.invalid/v1?endpoint=" + host) == Provider.UNKNOWN


@pytest.mark.parametrize(("name", "_host", "key", "_default"), CASES)
def test_unrelated_key_cannot_authenticate(
    monkeypatch: pytest.MonkeyPatch, name: str, _host: str, key: str, _default: Mode
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "other-service")
    monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv("BIGMODEL_API_KEY", raising=False)
    if name == "zhipuai":
        monkeypatch.setenv("ZAI_API_KEY", "different-region")
    if name == "zai":
        monkeypatch.setenv("ZHIPUAI_API_KEY", "different-region")
    with pytest.raises(ConfigurationError, match=key):
        instructor.from_provider(name + "/model")


@pytest.mark.parametrize(("name", "_host", "key", "default"), CASES)
@pytest.mark.parametrize("existing", [False, True])
async def test_gateway_wire(wire_server, monkeypatch, own_sdk, name, _host, key, default, existing, asynchronous):
    base_url, received = wire_server
    factory = getattr(instructor, "from_" + name)
    monkeypatch.setenv(key, "key-for-" + name)
    if existing:
        cls = openai.AsyncOpenAI if asynchronous else openai.OpenAI
        client = factory(await own_sdk(cls(api_key="explicit-key", base_url=base_url)), model="org/model")
    else:
        client = factory("org/model", base_url=base_url, async_client=asynchronous)
        await own_sdk(client.client)
    assert client.provider is Provider(name) and client.mode is default
    previous = len(received)
    assert (await resolve(client.create(Contact, turn("Ada")), asynchronous)).name == "Ada"
    [(path, headers, body)] = received[previous:]
    assert path == "/v1/chat/completions" and body["model"] == "org/model"
    assert headers["authorization"] == "Bearer " + ("explicit-key" if existing else "key-for-" + name)
    assert ("tools" in body) == (default is Mode.TOOLS)


def test_regional_key_alias_and_supported_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ZHIPUAI_API_KEY", raising=False)
    monkeypatch.setenv("BIGMODEL_API_KEY", "regional-test")
    client = instructor.from_zhipuai("model")
    assert isinstance(client.client, openai.OpenAI)
    with client.client:
        assert client.client.api_key == "regional-test"
    assert mode_registry.is_registered(Provider.HUBRIS, Mode.PARALLEL_TOOLS)
    assert mode_registry.is_registered(Provider.REQUESTY, Mode.JSON_SCHEMA)
    assert not mode_registry.is_registered(Provider.SARVAM, Mode.PARALLEL_TOOLS)
    assert not mode_registry.is_registered(Provider.MINIMAX, Mode.JSON_SCHEMA)
    with pytest.raises(ModeError):
        instructor.from_minimax("model", api_key="test", mode=Mode.RESPONSES_TOOLS)


def test_legacy_provider_modes_and_invalid_url() -> None:
    with openai.OpenAI(api_key="test") as sdk:
        with mode_warning(Mode.SARVAM_JSON):
            assert instructor.from_sarvam(sdk, mode=Mode.SARVAM_JSON).mode is Mode.MD_JSON
        with mode_warning(Mode.MINIMAX_TOOLS):
            assert instructor.from_minimax(sdk, mode=Mode.MINIMAX_TOOLS).mode is Mode.TOOLS
    assert get_provider("https://[broken") == Provider.UNKNOWN


@pytest.mark.parametrize("provider", ["zai", "openrouter", "azure"])
@pytest.mark.parametrize("explicit", [False, True])
async def test_only_explicit_account_options_cross_gateways(
    wire_server, monkeypatch, own_sdk, provider, explicit, asynchronous
):
    base_url, received = wire_server
    for field in ("ORG_ID", "PROJECT_ID", "ADMIN_KEY", "WEBHOOK_SECRET"):
        monkeypatch.setenv("OPENAI_" + field, "other-account")
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "X-Secret: ambient\nAuthorization: Bearer other-account")
    options = {"organization": "org-fixture", "project": "proj-fixture"} if explicit else {}
    endpoint = {"azure_endpoint" if provider == "azure" else "base_url": base_url}
    client = instructor.from_provider(
        provider + "/model",
        api_key="fixture",
        async_client=asynchronous,
        default_headers={"X-Own": "ok"},
        **endpoint,
        **options,
    )
    sdk = await own_sdk(client.client)
    assert isinstance(sdk, openai.AsyncOpenAI if asynchronous else openai.OpenAI)
    assert (await resolve(client.create(Contact, turn("Ada"), max_retries=0), asynchronous)).name == "Ada"
    _, headers, body = received[-1]
    assert "other-account" not in repr(headers)
    assert headers.get("openai-organization") == options.get("organization")
    assert headers.get("openai-project") == options.get("project")
    assert "x-secret" not in headers and headers["x-own"] == "ok"
    assert not {"organization", "project"}.intersection(body)
    assert not getattr(sdk, "admin_api_key", None) and not getattr(sdk, "webhook_secret", None)


@pytest.mark.parametrize("name", ["anyscale", "together", "databricks", "deepseek"])
@pytest.mark.parametrize(
    "options",
    [{}, {"async_client": True}, {"api_key": "test-key", "base_url": "https://test.example.com", "timeout": 30}, None],
    ids=["defaults", "async", "kwargs", "sdk"],
)
def test_compatible_factories_dispatch_by_argument(name, options):
    factory = getattr(instructor.v2, "from_" + name)
    if options is None:
        with (
            openai.OpenAI(api_key="test-key") as sdk,
            patch("instructor.v2.providers.openai.client._from_openai_compat") as bind,
        ):
            assert factory(sdk, mode=Mode.TOOLS) is bind.return_value
            bind.assert_called_once_with(sdk, provider=Provider(name), mode=Mode.TOOLS, model=None)
    else:
        with patch("instructor.from_provider") as build:
            assert factory("test-model", mode=Mode.TOOLS, **options) is build.return_value
            build.assert_called_once_with(f"{name}/test-model", mode=Mode.TOOLS, **{"async_client": False, **options})


@settings(max_examples=12)
@given(reasoning=st.text())
def test_deepseek_preserves_thinking_on_a_tool_retry(reasoning: str) -> None:
    import json

    from instructor import from_provider
    from tests import openai_http as http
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
