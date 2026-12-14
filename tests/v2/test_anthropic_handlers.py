"""Anthropic SDK contracts, including local HTTP round trips with both client types."""

import json
import warnings
from collections.abc import Iterable
from copy import deepcopy
from typing import Any

import anthropic
import pytest
from anthropic.types import TextBlock
from anthropic.types.beta import BetaMessage
from hypothesis import example, given, settings, strategies as st
from pydantic import ConfigDict, ValidationError, create_model

from instructor import Mode, Provider, from_anthropic
from instructor.processing.response import process_response, process_response_async
from instructor.v2.core.registry import mode_registry
from instructor.v2.dsl.iterable import IterableModel
from tests._models import User, turn
from tests.coverage._anthropic import message, sdk_httpx, tool
from tests.coverage._streams import collect_items, partition, resolve

ADA = User(name="Ada", age=36)
BASE: dict[str, Any] = dict(model="claude-local", max_tokens=64, messages=turn("Ada is 36"))


def handlers(mode: Mode):
    return mode_registry.get_handlers(Provider.ANTHROPIC, mode)


@given(st.from_regex(r"[a-z][a-z_]{0,10}", fullmatch=True) | st.none())
@settings(max_examples=16)
def test_only_single_model_forces_one_tool_by_schema_title(title):
    """#2477. Force the declared name and allow parallel or explicit choices."""
    answer = create_model("Answer", answer=(float, ...), __config__=ConfigDict(title=title))
    prepare = handlers(Mode.TOOLS).request_handler
    _, row = prepare(answer, BASE)
    name = title or answer.__name__
    assert row["tools"][0]["name"] == name
    assert row["tool_choice"] == dict(type="tool", name=name, disable_parallel_tool_use=True)
    auto = {"type": "auto"}
    assert prepare(Iterable[User], BASE)[1]["tool_choice"] == auto
    assert prepare(answer, dict(BASE, tool_choice=auto))[1]["tool_choice"] == auto


@pytest.mark.parametrize("config", [None, anthropic.NOT_GIVEN, anthropic.omit, {"effort": "low"}])
def test_schema_replaces_tools_and_retains_output_settings(config):
    options = dict(BASE, output_config=config, tools=[{"name": "stale"}], tool_choice={"type": "auto"})
    before = deepcopy(options, {id(s): s for s in (anthropic.NOT_GIVEN, anthropic.omit)})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, row = handlers(Mode.JSON_SCHEMA).request_handler(User, options)
    fmt = {"type": "json_schema", "schema": anthropic.transform_schema(User)}
    assert row["output_config"] == dict(config if isinstance(config, dict) else {}, format=fmt)
    assert not {"output_format", "betas", "tools", "tool_choice", "system"}.intersection(row)
    assert options == before


def mock_sdk(reply, asynchronous):
    sdk = anthropic.AsyncAnthropic if asynchronous else anthropic.Anthropic
    http = sdk_httpx.AsyncClient if asynchronous else sdk_httpx.Client
    return sdk(api_key="local-only", http_client=http(transport=sdk_httpx.MockTransport(reply)))


@given(cuts=st.lists(st.integers(1, len(ADA.model_dump_json()) - 1), unique=True, max_size=10))
@settings(max_examples=12)
async def test_default_sdk_tools_stream_partial_json(cuts, asynchronous):
    """64d887ef, 8513e6e5. Both clients stream partials over the stable Messages endpoint."""
    parts = partition(ADA.model_dump_json(), cuts)

    def reply(request):
        assert request.url.path == "/v1/messages" and not request.url.query
        body = json.loads(request.content)
        assert body["stream"] and body["tool_choice"]["name"] == body["tools"][0]["name"]
        events = []
        for part in parts:
            delta = dict(type="input_json_delta", partial_json=part)
            event = json.dumps(dict(type="content_block_delta", index=0, delta=delta))
            events.append(f"event: content_block_delta\ndata: {event}\n\n")
        return sdk_httpx.Response(200, text="".join(events), headers={"content-type": "text/event-stream"})

    client = mock_sdk(reply, asynchronous)
    try:
        values = await collect_items(from_anthropic(client).create_partial(User, **BASE), asynchronous)
        assert len(values) == len(parts)
        assert values[-1].model_dump() == ADA.model_dump() and isinstance(values[-1], User)
    finally:
        await resolve(client.close(), asynchronous)


@pytest.mark.parametrize("beta", [False, True])
async def test_native_schema_over_http(beta, asynchronous):
    bodies = []

    def reply(request):
        bodies.append(json.loads(request.content))
        body = message(TextBlock(type="text", text=ADA.model_dump_json())).model_dump(exclude_none=True)
        return sdk_httpx.Response(200, json=body)

    client = mock_sdk(reply, asynchronous)
    try:
        wrapped = from_anthropic(client, mode=Mode.JSON_SCHEMA, beta=beta)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            user = await resolve(
                wrapped.create(response_model=User, max_retries=0, output_config={"effort": "low"}, **BASE),
                asynchronous,
            )
    finally:
        await resolve(client.close(), asynchronous)
    (body,) = bodies
    assert isinstance(user, User) and user.model_dump() == ADA.model_dump()
    assert body["output_config"]["effort"] == "low"
    assert body["output_config"]["format"] == {"type": "json_schema", "schema": anthropic.transform_schema(User)}
    assert not {"output_format", "tools"}.intersection(body)


@pytest.mark.parametrize("mode", [Mode.JSON, Mode.JSON_SCHEMA])
def test_json_modes_parse_beta_message(mode):
    raw = message(TextBlock(type="text", text=ADA.model_dump_json()))
    response = BetaMessage.model_validate(raw.model_dump())
    assert handlers(mode).response_parser(response, User) == ADA


@given(control=st.integers(0, 31).map(chr))
@example(control="\n")
def test_json_control_characters_respect_strictness(control):
    """6491aec2. Only permissive mode admits an unescaped control character."""
    text = ADA.model_dump_json().replace("Ada", f"A{control}da")
    reply = message(TextBlock(type="text", text=text))
    params: dict[str, Any] = dict(response_model=User, stream=False, mode=Mode.JSON, provider=Provider.ANTHROPIC)
    with pytest.raises(ValidationError):
        process_response(reply, strict=True, **params)
    assert process_response(reply, strict=False, **params).name == f"A{control}da"


@given(names=st.lists(st.text(max_size=12), max_size=5))
@settings(max_examples=15)
async def test_iterable_dispatch_preserves_order_and_raw_response(names, asynchronous):
    users = [User(name=name, age=i) for i, name in enumerate(names)]
    model = IterableModel(User)
    reply = message(tool(model.__name__, {"tasks": [u.model_dump() for u in users]}), stop_reason="tool_use")
    process = process_response_async if asynchronous else process_response
    items = await resolve(process(reply, response_model=model, stream=False, provider=Provider.ANTHROPIC), asynchronous)
    assert items == users and items._raw_response is reply
