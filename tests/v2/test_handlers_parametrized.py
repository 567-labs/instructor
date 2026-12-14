"""Check every binding and exercise the wire contract once per shared adapter and mode."""

from __future__ import annotations

import json
from collections.abc import Iterable
from copy import deepcopy
from importlib import import_module
from inspect import signature
from operator import attrgetter
from types import GenericAlias, SimpleNamespace as Reply
from typing import Any

import pytest
from hypothesis import given, strategies as st
from pydantic import ValidationError

from instructor import Mode, Provider
from instructor.processing import handle_reask_kwargs
from instructor.processing.function_calls import response_schema
from instructor.v2.core.errors import ConfigurationError, IncompleteOutputException, ResponseParsingError
from instructor.v2.core.handler import ModeHandler
from instructor.v2.core.provider_specs import PROVIDER_SPECS
from instructor.v2.core.registry import mode_registry, normalize_mode
from tests._models import turn
from tests.coverage._openai import chat_completion, function_response
from tests.v2._answers import Answer as DefaultAnswer, Person, sdk_response, wire_schema

pytestmark = pytest.mark.filterwarnings("error::DeprecationWarning")
PAIRS = [(p, m) for p, spec in PROVIDER_SPECS.items() for m in spec.supported_modes]
SHARED = {PROVIDER_SPECS[p].handler_module: p for p in (Provider.OPENAI, Provider.GENAI)}
WIRE = {p: SHARED.get(spec.handler_module, p) for p, spec in PROVIDER_SPECS.items()}
wire_cases = pytest.mark.parametrize(
    "provider,mode", [(p, m) for p, m in PAIRS if WIRE[p] is p], ids=attrgetter("value")
)
message_cases = pytest.mark.parametrize("messages", [[], turn("What is 2+2?")], ids=["empty", "user"])
SDK_VARIANTS = [Provider.COHERE, Provider.MISTRAL, Provider.XAI]


@pytest.mark.parametrize("provider,mode", PAIRS, ids=attrgetter("value"))
def test_registered_handlers(provider, mode):
    assert normalize_mode(provider, mode) is mode
    assert mode_registry.is_registered(provider, mode)
    assert provider in mode_registry.get_providers_for_mode(mode)
    owner = mode_registry.get_handler_class(provider, mode)
    assert owner is not None
    assert issubclass(owner, ModeHandler)
    assert getattr(owner, "mode", None) is mode
    # Extensions may call the parent correction explicitly from an override.
    signature(owner.handle_reask).bind(None, kwargs={}, response=None, exception=ValueError())
    if provider in (Provider.COHERE, Provider.MISTRAL, Provider.WRITER):
        # These named classes are also public imports.
        suffix = {Mode.TOOLS: "Tools", Mode.JSON_SCHEMA: "JSONSchema", Mode.MD_JSON: "MDJSON"}[mode]
        module = import_module(f"instructor.v2.providers.{provider.value}.handlers")
        assert getattr(module, f"{provider.value.title()}{suffix}Handler") is owner
    handlers = mode_registry.get_handlers(provider, mode)
    assert all(map(callable, (handlers.request_handler, handlers.reask_handler, handlers.response_parser)))
    # A shared module can omit a duplicate wire case only while every callback
    # is the very same function bound to the same instance, including streams.
    shared = mode_registry.get_handlers(WIRE[provider], mode)
    assert type(shared) is type(handlers)
    assert vars(shared).keys() == vars(handlers).keys()
    for name, actual in vars(handlers).items():
        expected = getattr(shared, name)
        assert getattr(actual, "__func__", actual) is getattr(expected, "__func__", expected)
        assert getattr(actual, "__self__", None) is getattr(expected, "__self__", None)


class Answer(DefaultAnswer, strict=True):
    """Same wire name, opposite validation default."""


_SCHEMA = response_schema(DefaultAnswer)


@pytest.fixture
def handlers(provider, mode):
    match provider, mode:
        case Provider.GENAI, _:
            pytest.importorskip("google.genai")
        case Provider.MISTRAL, Mode.JSON_SCHEMA:
            pytest.importorskip("mistralai")
    return mode_registry.get_handlers(provider, mode)


def _response_model(mode: Mode, target: type[DefaultAnswer] = _SCHEMA) -> Any:
    return GenericAlias(Iterable, target) if mode == Mode.PARALLEL_TOOLS else target


def _response(provider: Provider, mode: Mode, payload: dict[str, Any], *, limited=False, name="Answer") -> Any:
    text = json.dumps(payload)
    tool_text = text if provider is Provider.COHERE else None
    status = "incomplete" if limited else "completed"
    match mode:
        case Mode.RESPONSES_TOOLS:
            return function_response("test", name, text, status=status)
        case Mode.TOOLS | Mode.TOOLS_STRICT | Mode.PARALLEL_TOOLS:
            return sdk_response(provider, [(name, payload)], text=tool_text, limited=limited)
        case Mode.MD_JSON:
            text = f"```json\n{text}\n```"
    return sdk_response(provider, [], text=text, limited=limited)


@wire_cases
@message_cases
def test_prepare_raw_request(provider, mode, handlers, messages):
    kwargs = {"messages": deepcopy(messages)}
    if (provider, mode) == (Provider.ANTHROPIC, Mode.JSON_SCHEMA):
        with pytest.raises(ConfigurationError, match="requires a `response_model`"):
            handlers.request_handler(None, kwargs)
        return
    model, result = handlers.request_handler(None, kwargs)
    assert (model, kwargs) == (None, {"messages": messages})
    if provider not in (Provider.GENAI, Provider.BEDROCK):
        assert result == kwargs


@wire_cases
@message_cases
def test_prepare_request(provider, mode, handlers, messages):
    options: dict[str, Any] = {}
    match provider, mode:
        case Provider.ANTHROPIC, Mode.TOOLS | Mode.PARALLEL_TOOLS:
            options["tool_choice"] = {"type": "any"}
        case _, Mode.TOOLS | Mode.PARALLEL_TOOLS if provider not in (Provider.GENAI, Provider.BEDROCK):
            options["tool_choice"] = "none"
    original = dict(messages=messages, **options)
    kwargs = deepcopy(original)
    model, result = handlers.request_handler(_response_model(mode), kwargs)
    assert model is not None
    assert kwargs == original
    assert options.items() <= result.items()
    if provider not in (Provider.GENAI, Provider.PERPLEXITY):
        assert result["messages"] is not kwargs["messages"]
    handlers.reask_handler(result, _response(provider, mode, {}), ValueError("answer is required"))
    assert kwargs == original


def check_cohere_schema(mode, request, history):
    key, field = ("chat_history", "message") if history else ("messages", "content")
    match mode:
        case Mode.JSON_SCHEMA:
            assert request["response_format"] == {"type": "json_object", "schema": Person.model_json_schema()}
        case Mode.TOOLS:
            prompt, _ = request[key]
            assert all(p in prompt[field] for p in ("Extract a valid Person", "address", "age"))
        case Mode.MD_JSON:
            prompt = request["message"] if history else request["messages"][-1]["content"]
            assert all(p in prompt for p in ("question", "markdown code block", "Schema:"))


def check_nested_schema(provider, mode, model, request, history):
    required = list(Person.model_fields) if provider is Provider.OPENAI else ["name", "address"]
    match mode, provider:
        case _, Provider.COHERE:
            check_cohere_schema(mode, request, history)
        case Mode.JSON_SCHEMA, Provider.XAI:
            assert model is Person
            assert request["_xai_json_schema"] == {"name": "Person", "schema": Person.model_json_schema()}
        case Mode.JSON_SCHEMA, _:
            _, schema = wire_schema(mode, request)
            assert schema["$defs"]["Address"]["required"] == ["city"]
            assert schema["required"] == required
        case Mode.TOOLS, _:
            spec = request["_xai_tool"] if provider is Provider.XAI else wire_schema(mode, request)[0]
            assert spec["name"] == "Person"
            assert sorted(spec["parameters"]["required"]) == ["address", "name"]
            assert spec["parameters"]["properties"].keys() == {"name", "address", "tags", "age"}
        case _:
            system = request["messages"][0]
            assert system["role"] == "system"
            assert system["content"].startswith("Be helpful.\n\n") == history
            assert all(p in system["content"] for p in ('"age"', "json_schema"))


@pytest.mark.parametrize("provider", [Provider.OPENAI, Provider.WRITER, *SDK_VARIANTS])
@pytest.mark.parametrize("mode", [Mode.TOOLS, Mode.MD_JSON, Mode.JSON_SCHEMA])
@pytest.mark.parametrize("history", [False, True])
def test_nested_request_and_validated_reply(provider, mode, history, handlers):
    options: dict[str, Any] = dict(max_tokens=500, temperature=0.7)
    match history, provider:
        case True, Provider.COHERE:
            options.update(message="question", chat_history=[{"role": "user", "message": "hello"}])
        case True, _:
            options["messages"] = [{"role": "system", "content": "Be helpful."}, *turn("question")]
        case _:
            options["messages"] = turn("question")
    before = deepcopy(options)
    assert handlers.request_handler(None, options) == (None, before)
    model, request = handlers.request_handler(Person, options)
    assert options == before
    assert model is not None
    assert issubclass(model, Person)
    assert (request["max_tokens"], request["temperature"]) == (500, 0.7)
    check_nested_schema(provider, mode, model, request, history)
    answer = {"name": "Ada", "age": 37, "address": {"city": "London"}, "tags": None}
    reply = _response(provider, mode, answer, name="Person")
    result = handlers.response_parser(reply, model, strict=True)
    assert isinstance(result, Person)
    assert result.model_dump() == answer


def parse(provider, mode, reply, target=_SCHEMA, **options):
    model = _response_model(mode, target)
    result = mode_registry.get_handlers(provider, mode).response_parser(reply, model, **options)
    if mode == Mode.PARALLEL_TOOLS:
        (result,) = result
    return result


@wire_cases
def test_parse_response(provider, mode):
    reply = _response(provider, mode, {"answer": 4.0})
    result = parse(provider, mode, reply, validation_context={"scale": 3}, strict=True)
    assert isinstance(result, DefaultAnswer)
    assert result.answer == 12.0
    # A provider parser must carry both settings through to Pydantic.
    text = _response(provider, mode, {"answer": "4"})
    with pytest.raises(ValidationError):
        parse(provider, mode, text, strict=True)
    assert parse(provider, mode, text, target=Answer, strict=False).answer == 4.0


@wire_cases
@pytest.mark.usefixtures("handlers")
def test_reask_after_actual_validation_error(provider, mode):
    reply = _response(provider, mode, {"wrong": "field"})
    with pytest.raises(ValidationError) as error:
        parse(provider, mode, reply)
    assert error.value.errors()[0]["loc"] == ("answer",)
    key, history = ("contents", []) if provider is Provider.GENAI else ("messages", turn("Original"))
    before = deepcopy(history)
    result = handle_reask_kwargs({key: history}, mode, reply, error.value, provider=provider)
    assert len(result[key]) > len(before)
    assert result[key][: len(before)] == history == before


@wire_cases
def test_length_limit_precedes_validation(provider, mode):
    """Even a valid object cannot certify that the provider finished the response."""
    reply = _response(provider, mode, {"answer": 4.0}, limited=True)
    with pytest.raises(IncompleteOutputException) as error:
        parse(provider, mode, reply)
    assert error.value.last_completion is reply


def alternate_replies(provider, mode, data):
    text = json.dumps(data)
    texts = [text]
    match mode, provider:
        case (Mode.MD_JSON, _) | (Mode.TOOLS, Provider.XAI):
            texts.append(f"```json\n{text}\n```")
    args = (data, text) if mode is Mode.TOOLS else ()
    calls = [Reply(tool_calls=[Reply(function=Reply(name="Answer", arguments=a))]) for a in args]
    match provider, mode:
        case Provider.MISTRAL, Mode.TOOLS:
            return [Reply(choices=[Reply(message=call)]) for call in calls]
        case Provider.MISTRAL, _:
            return [chat_completion(content=t) for t in texts]
        case Provider.XAI, _:
            return [item for t in texts for item in (Reply(text=t), Reply(content=t), Reply(content=[t]))] + calls
    assert provider is Provider.COHERE
    replies = [Reply(text=t) for t in texts]
    replies.extend(Reply(message=Reply(content=[Reply(type="text", text=t)])) for t in texts)
    if mode is Mode.TOOLS:
        replies.append(Reply(tool_calls=[Reply(parameters=data)]))
    return replies


@pytest.mark.parametrize("provider", SDK_VARIANTS)
@pytest.mark.parametrize("mode", [Mode.TOOLS, Mode.JSON_SCHEMA, Mode.MD_JSON])
@given(st.integers(-(10**5), 10**5), st.booleans())
def test_sdk_variants_preserve_context(provider, mode, value, strict):
    for reply in alternate_replies(provider, mode, {"answer": value}):
        result = parse(provider, mode, reply, DefaultAnswer, validation_context={"scale": 3}, strict=strict)
        assert isinstance(result, DefaultAnswer)
        assert result.answer == value * 3
        # Cohere attaches the completion in the public retry loop.
        assert (vars(result).get("_raw_response") is reply) == (provider is not Provider.COHERE)


@pytest.mark.parametrize(
    "mode,message",
    [
        (Mode.TOOLS, "No tool calls returned"),
        (Mode.MD_JSON, "Could not extract JSON"),
        (Mode.JSON_SCHEMA, "Could not parse"),
    ],
)
def test_missing_payload(mode, message):
    with pytest.raises(ValueError, match=message):
        parse(Provider.XAI, mode, Reply(), DefaultAnswer)


@pytest.mark.parametrize(
    "provider,content,message,label",
    [
        (Provider.MISTRAL, '{"answer":"bad"}', "No tool calls found", Mode.TOOLS.name),
        (Provider.WRITER, None, "No tool calls in Writer", Mode.TOOLS.value),
    ],
)
def test_missing_tool_call(provider, content, message, label):
    reply = chat_completion(content=content)
    with pytest.raises(ResponseParsingError, match=message) as error:
        parse(provider, Mode.TOOLS, reply, DefaultAnswer)
    assert error.value.raw_response is reply
    assert error.value.mode == label


@pytest.mark.parametrize("provider", [Provider.MISTRAL, Provider.WRITER, Provider.XAI])
@pytest.mark.parametrize(
    "mode,calls",
    [(Mode.TOOLS, []), (Mode.TOOLS, [("Answer", {"answer": "bad"})]), (Mode.MD_JSON, []), (Mode.JSON_SCHEMA, [])],
)
def test_direct_reask_with_and_without_tool_calls(provider, mode, calls):
    handler = mode_registry.get_handlers(provider, mode)
    turns = turn("extract")
    kwargs = {"messages": turns}
    raw = sdk_response(provider, calls, text='{"answer":"bad"}')
    result = handler.reask_handler(kwargs, raw, ValueError("bad score"))
    assert result is not kwargs
    # Public retries isolate xAI's shared legacy list.
    assert (result["messages"] is turns) == (provider is Provider.XAI)
    assert turns[:1] == turn("extract")
    assert (len(turns) == 1) == (provider is not Provider.XAI)
    schema = mode is not Mode.TOOLS
    roles = ["user", "assistant", "user"]
    match provider, schema, bool(calls):
        case Provider.XAI, True, _:
            roles = ["user", "user"]
        case Provider.MISTRAL | Provider.WRITER, False, True:
            roles[-1] = "tool"
    assert [row["role"] for row in result["messages"]] == roles
    hint = "Correct your JSON" if (provider, schema) == (Provider.WRITER, True) else "Validation Error"
    assert all(s in result["messages"][-1]["content"] for s in (hint, "bad score"))
