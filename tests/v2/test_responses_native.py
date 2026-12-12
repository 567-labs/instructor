"""Native Responses extraction against the installed OpenAI Python SDK."""

import json
from contextlib import asynccontextmanager
from copy import copy, deepcopy
from types import MappingProxyType, SimpleNamespace
from typing import Any

import pytest
from hypothesis import example, given, settings, strategies as st
from openai.types.chat import ChatCompletion
from openai.types.responses import Response, ResponseReasoningItem

from instructor import Mode, from_openai
from instructor.batch import BatchJob, BatchProcessor, BatchRequest
from instructor.batch.models import BatchError, BatchSuccess
from instructor.v2.core.errors import IncompleteOutputException, ResponseParsingError
from instructor.v2.providers.openai.handlers import _ResponsesSchema
from tests import openai_http as http
from tests._models import turn as prompt
from tests.coverage._openai import chat_completion, function_response, tool_call
from tests.coverage._streams import collect_chunks, collect_items, partition, resolve
from tests.v2._answers import Value

OPENAI = "https://api.openai.com/v1"
BASE = "https://local.invalid/v1"
REASON = {"id": "rs_1", "type": "reasoning", "summary": [], "encrypted_content": "opaque"}


def message(text, phase="final_answer", *, refused=False):
    content = [dict(type="output_text", annotations=[], text=text)]
    if refused:
        content.append(dict(type="refusal", refusal="declined"))
    return dict(type="message", id="msg_" + phase, role="assistant", phase=phase, status="completed", content=content)


def output(*items, status="completed"):
    return dict(output=list(items), id="resp1", status=status)


@asynccontextmanager
async def exchange(asynchronous, *replies, host=BASE, model="offline", mode=Mode.TOOLS, path="/v1/responses"):
    calls = []

    def send(request):
        assert request.url.path == path
        reply = replies[len(calls)]
        calls.append(json.loads(request.content))
        return reply if isinstance(reply, http.Response) else http.Response(200, json=reply)

    async with http.connected(host, asynchronous, send) as sdk:
        yield from_openai(sdk, model=model, mode=mode), calls
    assert len(calls) == len(replies)


@pytest.mark.parametrize("mode", [Mode.TOOLS, Mode.RESPONSES_TOOLS])
async def test_create_with_completion_without_model_returns_raw_completion(asynchronous, mode):
    chat = mode is Mode.TOOLS
    path = "/v1/chat/completions" if chat else "/v1/responses"
    reply = chat_completion(content="hello").model_dump() if chat else output(message("hello"))
    async with exchange(asynchronous, reply, mode=mode, path=path) as (client, calls):
        call = client.create_with_completion(messages=prompt("hi"), response_model=None, model="local")
        result, raw = await resolve(call, asynchronous)
    assert result is raw and isinstance(raw, ChatCompletion if chat else Response)
    assert "tools" not in calls[0]


@pytest.mark.parametrize("server_state", [False, True])
@pytest.mark.parametrize(
    "options",
    [
        {"safety_identifier": "anonymous", "prompt_cache_key": "extract"},
        {"user": "anonymous", "prompt": {"id": "pmpt_example", "version": "2"}},
    ],
    ids=["current-options", "explicit-legacy-options"],
)
async def test_native_retry_and_replay_across_sdk_boundary(asynchronous, server_state, options):
    history = [
        ResponseReasoningItem.model_validate(REASON),
        {"type": "function_call_output", "call_id": "fc_previous", "output": "ok"},
    ]
    controls: dict[str, Any] = dict(
        model="caller-model",
        instructions="Extract a value",
        service_tier="auto",
        store=server_state,
        tools=[{"type": "web_search"}],
        parallel_tool_calls=False,
        tool_choice="auto",
        include=["reasoning.encrypted_content"],
        reasoning={"effort": "low"},
        text={"verbosity": "low"},
        max_output_tokens=350,
        **options,
    )
    controls["conversation" if server_state else "previous_response_id"] = "prior"
    first = [REASON, message('{"value":-99}', "commentary"), message('{"value":"bad"}')]

    original = deepcopy(controls)
    conflict = dict(max_tokens=4, max_completion_tokens=5, reasoning_effort="high", verbosity="high")
    responses = (output(*first), output(*first[:-1], message('{"value":42}')))
    async with exchange(asynchronous, *responses) as (client, calls):
        call = client.responses.create_with_completion(input=history, response_model=Value, **conflict, **controls)
        result, raw = await resolve(call, asynchronous)
    assert controls == original and result.value == 42 and raw.id == "resp1"
    initial, retry = calls
    assert initial["input"] == [REASON, history[1]]
    assert retry["input"][:-1] == ([] if server_state else initial["input"] + first)
    assert "value" in retry["input"][-1]["content"]
    for body in calls:
        fmt = body["text"].pop("format")
        assert fmt["type"] == "json_schema" and fmt["name"] == "Value" and fmt["strict"]
        assert fmt["schema"]["required"] == ["value"] and fmt["schema"]["additionalProperties"] is False
        body.pop("input")
        assert body == controls


@pytest.mark.parametrize("mode", [Mode.TOOLS, Mode.RESPONSES_TOOLS])
@pytest.mark.parametrize("status", ["failed", "cancelled", "incomplete", "refused"])
async def test_unsuccessful_responses_are_terminal_and_keep_payload(asynchronous, mode, status):
    reply = message('{"value":42}', refused=status == "refused")
    status = "completed" if status == "refused" else status

    async with exchange(asynchronous, output(reply, status=status), mode=mode) as (client, _):
        with pytest.raises(IncompleteOutputException) as failure:
            await resolve(client.responses.create(response_model=Value, input="extract"), asynchronous)
    assert failure.value.last_completion is not None
    assert failure.value.last_completion.status == status


def test_raw_options_and_missing_answers():
    handler = _ResponsesSchema()
    with pytest.raises(ValueError, match="conversation"):
        handler.prepare_request(None, {"conversation": "a", "previous_response_id": "b"})
    with pytest.raises(ValueError, match="background"):
        handler.prepare_request(Value, {"background": True})
    with pytest.raises(ResponseParsingError):
        handler.parse_response(
            SimpleNamespace(output=[SimpleNamespace(type="message", phase="commentary")], output_text='{"value":3}'),
            Value,
        )
    with pytest.raises(IncompleteOutputException, match="caller tool"):
        handler.parse_response(
            SimpleNamespace(output=[SimpleNamespace(type="function_call", arguments='{"value":3}')]), Value
        )

    from instructor.v2.core.client import Response

    assert Response._normalize_messages(None, {"prompt": {"id": "pmpt"}}) == []
    assert handler.prepare_request(None, {"max_completion_tokens": 2, "background": True})[1] == {
        "messages": [],
        "max_output_tokens": 2,
        "background": True,
    }


@given(st.integers(), st.lists(st.integers(), max_size=20))
async def test_native_stream_requires_answer_deltas_from_one_output_item(asynchronous, value, cuts):
    answer = json.dumps({"value": value})

    def delta(index, part):
        return SimpleNamespace(type="response.output_text.delta", output_index=index, delta=part)

    events = [
        SimpleNamespace(type="response.function_call_arguments.delta", output_index=0, delta=answer),
        SimpleNamespace(type="response.output_item.added", output_index=1, item=SimpleNamespace(phase="commentary")),
        delta(1, "not JSON"),
        *(delta(2, part) for part in partition(answer, cuts)),
        delta(3, "foreign"),
        SimpleNamespace(type="response.completed"),
    ]
    chunks = await collect_chunks(_ResponsesSchema(), events, asynchronous)
    assert "".join(chunks) == answer


@pytest.mark.parametrize(
    "kind", [None, "error", "response.incomplete", "response.failed", "response.refusal.delta", "response.completed"]
)
async def test_empty_or_interrupted_text_stream_is_never_a_success(asynchronous, kind):
    events: list[Any] = [] if kind is None else [SimpleNamespace(type=kind, response=object())]
    with pytest.raises(IncompleteOutputException):
        await collect_chunks(_ResponsesSchema(), events, asynchronous)


@given(st.integers(), st.booleans())
async def test_terminal_failure_invalidates_valid_text_deltas(asynchronous, value, refused):
    answer = json.dumps({"value": value})
    final = output(message(answer, refused=refused), status="completed" if refused else "failed")
    events = [
        SimpleNamespace(type="response.output_text.delta", output_index=0, delta=answer),
        SimpleNamespace(type="response.completed", response=final),
    ]
    with pytest.raises(IncompleteOutputException) as error:
        await collect_chunks(_ResponsesSchema(), events, asynchronous)
    assert error.value.last_completion is final


@pytest.mark.parametrize("many", [False, True])
async def test_sdk_sse_extraction_and_stream_cleanup(asynchronous, many):
    document = '{"tasks":[{"value":42}]}' if many else '{"value":42}'
    items = [message('{"value":0}', "commentary"), message(document)]
    events = []
    for index, item in enumerate(items):
        events.append(dict(type="response.output_item.added", output_index=index, item=item))
        event = dict(
            type="response.output_text.delta", output_index=index, item_id=item["id"], content_index=0, logprobs=[]
        )
        events.extend(dict(event, delta=part) for part in partition(item["content"][0]["text"], [4, 8]))
    events.append(dict(type="response.completed", response=output(*items)))
    wire = "".join("data: " + json.dumps(dict(event, sequence_number=i)) + "\n\n" for i, event in enumerate(events))
    reply = http.Response(200, text=wire, headers={"Content-Type": "text/event-stream"})
    async with exchange(asynchronous, reply) as (client, calls):
        api = client.responses
        items_iter = (
            await resolve(api.create_iterable(response_model=Value, input="extract"), asynchronous)
            if many
            else api.create_partial(response_model=Value, input="extract")
        )
        results = await collect_items(items_iter, asynchronous)
        assert results[-1].value == 42 and (not many or len(results) == 1)
        assert calls[0]["stream"] is True and "tools" not in calls[0]
        assert reply.is_closed


@pytest.mark.parametrize(
    ("model", "effort", "route"),
    [
        ("gpt-6.2-sol", None, "schema"),
        ("gpt-6.1-terra", None, "schema"),
        ("gpt-5.2-pro", None, "function"),
        ("gpt-5.5-2026-04-23", None, "chat"),
        ("gpt-6.2-astra", "low", "schema"),
        ("gpt-6-sol", "none", "chat"),
    ],
)
@settings(max_examples=8)
@example(number=42)
@given(number=st.integers())
async def test_same_chat_call_selects_the_supported_protocol(asynchronous, model, effort, route, number):
    """8dfec89c. Send messages to a chat-capable endpoint for both kinds of client."""
    arguments = json.dumps({"value": number})
    path = "/v1/chat/completions" if route == "chat" else "/v1/responses"
    if route == "schema":
        reply = output(message(arguments))
    elif route == "chat":
        reply = chat_completion(tool_calls=[tool_call("Value", arguments)]).model_dump(mode="json")
    else:
        reply = function_response(model, "Value", arguments).model_dump(mode="json")
    async with exchange(asynchronous, reply, host=OPENAI, path=path) as (client, calls):
        opts: dict[str, Any] = {"reasoning_effort": effort} if effort else {}
        call = client.chat.completions.create(model=model, response_model=Value, messages=prompt(str(number)), **opts)
        assert (await resolve(call, asynchronous)).value == number
        assert client.responses.retrieve == client.client.responses.retrieve
    [body] = calls
    assert body["model"] == model
    if route == "chat":
        assert body["reasoning_effort"] == "none"
    else:
        assert body["store"] is False
        assert body.get("reasoning", {}).get("effort") == effort
        assert ("text" in body) == (route == "schema")
        if route == "function":
            assert body["tools"][0]["strict"] is False and body["tool_choice"]["name"] == "Value"


@given(st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=1), st.dates())
def test_snapshots_inherit_capabilities_only_on_openai_hosts(prefix, date):
    """2943697b. An absent endpoint must not break clients or opt a gateway into Responses."""
    from instructor.v2.core.openai_endpoints import prefer_responses

    def preferred(host, model):
        return prefer_responses(model, SimpleNamespace(base_url=SimpleNamespace(host=host)))

    model = "gpt-6.2-sol-" + date.isoformat()
    assert not prefer_responses(model, object())
    assert preferred(prefix + ".api.openai.com", model)
    assert not preferred("api.openai.com." + prefix, model)
    assert not preferred(prefix + "api.openai.com", model)
    assert not preferred("api.openai.com", prefix + "/" + model)


@pytest.mark.parametrize("model", ["gpt-6.2-sol", "gpt-5.4-pro"])
async def test_batch_job_matches_its_jsonl_endpoint_and_schema(monkeypatch, model):
    batch = BatchProcessor("openai/" + model, Value)
    turn = [{"role": "user", "content": "42"}]
    buf = batch.create_batch_from_messages([turn] * 2, max_tokens=4096)
    first, second = map(json.loads, buf.getvalue().splitlines())
    row = BatchRequest(model=model, response_model=Value, custom_id="request-0", messages=turn, max_tokens=4096)
    assert first == row.to_openai_format() == dict(second, custom_id="request-0")
    spec = first["body"]
    assert spec["input"] == turn and spec["store"] is False and spec["max_output_tokens"] == 4096
    assert spec.keys().isdisjoint({"max_tokens", "temperature", "strict", "messages"})
    if model.endswith("-pro"):
        assert spec["tools"][0]["name"] == "Value" and "text" not in spec
    else:
        assert spec["text"]["format"]["strict"] and "tools" not in spec
    expiry = {"anchor": "created_at", "seconds": 86400}

    def send(request):
        if request.url.path == "/v1/files":
            assert buf.getvalue() in request.content
            return http.Response(200, json={"id": "file"})
        assert request.url.path == "/v1/batches"
        body = json.loads(request.content)
        assert body["input_file_id"] == "file" and body["output_expires_after"] == expiry
        assert body["endpoint"] == first["url"] == "/v1/responses"
        return http.Response(200, json={"id": "job"})

    async with http.connected(BASE, False, send) as sdk:
        monkeypatch.setattr(batch.provider, "_client", lambda: sdk)
        assert batch.submit_batch(buf, output_expires_after=expiry) == "job"


@given(st.integers(), st.booleans())
def test_offline_responses_preserve_only_complete_intended_answers(value, function):
    answer = Value(value=value)
    args = answer.model_dump_json()
    result = dict(type="function_call", name="Value", arguments=args) if function else message(args)
    output = [message("noise", "commentary"), dict(type="function_call", name="other", arguments="{}"), result]
    batch = BatchProcessor("openai/gpt-5.4-pro" if function else "openai/gpt-6.2-sol", Value)

    def line(status):
        return json.dumps({"custom_id": "a", "response": {"body": {"output": output, "status": status}}})

    lines = line("completed") + "\n" + line("incomplete")
    success, failure = batch.parse_results(lines)
    assert isinstance(success, BatchSuccess) and isinstance(failure, BatchError)
    assert success.result == answer and failure.error_type == "incomplete_output"
    assert BatchJob.parse_from_string(lines, Value) == ([answer], [json.loads(line("incomplete"))])


async def test_copied_client_keeps_both_endpoints_and_its_own_defaults(asynchronous):
    from instructor.core import Hooks

    observed = []
    replies = [output(message('{"value":1}'))] * 3
    async with exchange(asynchronous, *replies, model="first") as (client, calls):
        await resolve(client.responses.create(input="one", response_model=Value), asynchronous)
        second = copy(client)
        second.kwargs = {"model": "second"}
        second.hooks = Hooks()
        second.on("completion:response", observed.append)
        for owner in (second, client):
            assert owner.responses.client is owner
            await resolve(owner.responses.create(input="one", response_model=Value), asynchronous)
    assert [call["model"] for call in calls] == ["first", "second", "first"] and len(observed) == 1


@given(st.text(min_size=1), st.booleans(), st.booleans())
def test_tool_history_conversion_preserves_ids_without_mutating_chat(ref, custom, preamble):
    from instructor.v2.core.messages import convert_messages

    kind = "custom" if custom else "function"
    field = "input" if custom else "arguments"
    item = dict(name="lookup", **{field: "42"})
    call = {"id": ref, "type": kind, kind: item}
    text = {"type": "text", "text": "found"}
    turns = [
        {"role": "assistant", "tool_calls": [call], "content": "Looking" if preamble else None},
        {"role": "tool", "tool_call_id": ref, "content": [text] if preamble else "found"},
    ]
    before = deepcopy(turns)
    native = convert_messages(map(MappingProxyType, turns), Mode.RESPONSES_TOOLS)
    assert turns == before and len(native) == 2 + preamble
    stem = "custom_tool_call" if custom else "function_call"
    assert native[-2] == dict(type=stem, call_id=ref, **item)
    assert native[-1] == dict(
        type=stem + "_output", call_id=ref, output=[dict(text, type="input_text")] if preamble else "found"
    )
    assert convert_messages(native, Mode.RESPONSES_TOOLS) == native


async def test_chat_media_and_tools_translate_on_an_automatic_route(asynchronous):
    media = [
        dict(type="file", file={"file_id": "file_1"}),
        dict(type="image_url", image_url=dict(detail="low", url="https://example.org/a.png")),
    ]
    choice = {"type": "function", "function": {"name": "lookup"}}
    tool: dict[str, Any] = {
        "type": "function",
        "function": dict(name="lookup", strict=False, parameters={"type": "object"}),
    }

    async with exchange(asynchronous, output(message('{"value":9}')), host=OPENAI, model="gpt-6.2-sol") as (
        client,
        calls,
    ):
        call = client.create(Value, [{"role": "user", "content": media}], tools=[tool], tool_choice=choice)
        assert (await resolve(call, asynchronous)).value == 9
    [body] = calls
    assert body["tools"] == [dict(type="function", **tool["function"])]
    assert body["tool_choice"] == dict(type="function", name="lookup")
    assert body["input"][0]["content"] == [
        dict(type="input_file", file_id="file_1"),
        dict(type="input_image", image_url="https://example.org/a.png", detail="low"),
    ]
