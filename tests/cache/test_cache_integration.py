"""Exercise response caching through the SDK's real Messages method."""

import json

import anthropic
from anthropic.types import TextBlock

import instructor
from instructor._types import Message
from instructor.cache import AutoCache
from tests._models import Answer
from tests.coverage._anthropic import message, sdk_httpx
from tests.coverage._streams import resolve


async def test_hoisted_system_prompt_partitions_anthropic_cache(asynchronous, own_sdk, monkeypatch):
    calls = []

    def send(request):
        calls.append(json.loads(request.content)["system"])
        reply = message(TextBlock(type="text", text=Answer(value=len(calls)).model_dump_json()))
        return sdk_httpx.Response(200, json=reply.model_dump(exclude_none=True))

    http = sdk_httpx.AsyncClient if asynchronous else sdk_httpx.Client
    factory = anthropic.AsyncAnthropic if asynchronous else anthropic.Anthropic
    sdk = factory(api_key="local", http_client=http(transport=sdk_httpx.MockTransport(send)))
    client = instructor.from_anthropic(await own_sdk(sdk), mode=instructor.Mode.JSON, model="local", cache=AutoCache())

    async def ask(prompt):
        messages: list[Message] = [{"role": "system", "content": prompt}, {"role": "user", "content": "hello"}]
        return (await resolve(client.create(Answer, messages), asynchronous)).value

    assert [await ask(prompt) for prompt in ("French", "German", "French")] == [1, 2, 1]
    assert len(calls) == 2 and calls[0] != calls[1]
    settings = {"api_key": "rotated", "organization": "org-id", "_credential_headers": {"X-Tenant": "two"}}
    for expected, (setting, value) in enumerate(settings.items(), 3):
        with monkeypatch.context() as patch:
            patch.setattr(sdk, setting, value)
            assert await ask("French") == expected == await ask("French")
    for setting in ("organization", "credentials"):
        with monkeypatch.context() as patch:
            patch.setattr(sdk, setting, object())
            assert await ask("French") != await ask("French")
    sdk._client.cookies.set("session", "another-account")
    assert await ask("French") != await ask("French")
