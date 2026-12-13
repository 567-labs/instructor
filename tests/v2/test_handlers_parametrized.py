"""Check every binding and exercise the wire contract once per shared adapter and mode."""

from __future__ import annotations

import json
from collections.abc import Iterable
from copy import deepcopy
from importlib import import_module
from inspect import signature
from operator import attrgetter
from types import GenericAlias, SimpleNamespace
from typing import Any

import pytest
from hypothesis import given, strategies as st
from pydantic import ValidationError

from instructor import Mode, Provider
from instructor.processing import handle_reask_kwargs
from instructor.processing.function_calls import response_schema
from instructor.v2.core.errors import ConfigurationError, ResponseParsingError
from instructor.v2.core.handler import ModeHandler
from instructor.v2.core.provider_specs import PROVIDER_SPECS
from instructor.v2.core.registry import mode_registry, normalize_mode
from tests._models import turn
from tests.coverage._openai import chat_completion, function_response
from tests.v2._answers import Answer as DefaultAnswer, Person, sdk_response

pytestmark = pytest.mark.filterwarnings("error::DeprecationWarning")
PAIRS = [(p, m) for p, spec in PROVIDER_SPECS.items() for m in spec.supported_modes]
SHARED = {PROVIDER_SPECS[p].handler_module: p for p in (Provider.OPENAI, Provider.GENAI)}


def wire_provider(provider: Provider) -> Provider:
    return SHARED.get(PROVIDER_SPECS[provider].handler_module, provider)


wire_cases = pytest.mark.parametrize(
    "provider,mode", [(p, m) for p, m in PAIRS if wire_provider(p) is p], ids=attrgetter("value")
)


@pytest.mark.parametrize("provider,mode", PAIRS, ids=attrgetter("value"))
def test_registered_handlers(provider, mode):
    assert normalize_mode(provider, mode) is mode
    assert mode_registry.is_registered(provider, mode)
    assert provider in mode_registry.get_providers_for_mode(mode)
    owner = mode_registry.get_handler_class(provider, mode)
    assert owner and issubclass(owner, ModeHandler) and getattr(owner, "mode", None) is mode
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
    shared = mode_registry.get_handlers(wire_provider(provider), mode)
    assert type(shared) is type(handlers)
    assert vars(shared).keys() == vars(handlers).keys()
    for name, actual in vars(handlers).items():
        expected = getattr(shared, name)
        assert getattr(actual, "__func__", actual) is getattr(expected, "__func__", expected)
        assert getattr(actual, "__self__", None) is getattr(expected, "__self__", None)


class Answer(DefaultAnswer, strict=True):
    """Same wire name, opposite validation default."""


_SCHEMA = response_schema(DefaultAnswer)


def require_request_sdk(provider, mode):
    if provider is Provider.GENAI:
        pytest.importorskip("google.genai")
    if provider == Provider.MISTRAL and mode == Mode.JSON_SCHEMA:
        pytest.importorskip("mistralai")


def _response_model(mode: Mode, target: type[DefaultAnswer] = _SCHEMA) -> Any:
    return GenericAlias(Iterable, target) if mode == Mode.PARALLEL_TOOLS else target


def _response(provider: Provider, mode: Mode, payload: dict[str, Any], *, limited=False, name="Answer") -> Any:
    is_tool = mode in {Mode.TOOLS, Mode.TOOLS_STRICT, Mode.PARALLEL_TOOLS}
    text = json.dumps(payload)
    if mode == Mode.RESPONSES_TOOLS:
        return function_response("test", name, text, status="incomplete" if limited else "completed")
    if mode == Mode.MD_JSON:
        text = f"```json\n{text}\n```"
    if provider is Provider.COHERE:
        tools = [SimpleNamespace(parameters=payload)] if is_tool else []
        return SimpleNamespace(text=text, tool_calls=tools, finish_reason="MAX_TOKENS" if limited else None)
    return sdk_response(provider, [(name, payload)] if is_tool else [], text=None if is_tool else text, limited=limited)


@wire_cases
@pytest.mark.parametrize("typed", [False, True])
def test_prepare_request(provider, mode, typed):
    require_request_sdk(provider, mode)
    handlers = mode_registry.get_handlers(provider, mode)
    messages = [] if provider is Provider.COHERE else turn("What is 2+2?")
    overrides: dict[str, Any] = {}
    if typed and mode in (Mode.TOOLS, Mode.PARALLEL_TOOLS) and provider not in (Provider.GENAI, Provider.BEDROCK):
        overrides["tool_choice"] = {"type": "any"} if provider is Provider.ANTHROPIC else "none"
    kwargs = dict(messages=messages, **overrides)
    original = deepcopy(kwargs)
    if not typed and provider == Provider.ANTHROPIC and mode == Mode.JSON_SCHEMA:
        with pytest.raises(ConfigurationError, match="requires a `response_model`"):
            handlers.request_handler(None, kwargs)
        return
    model, result = handlers.request_handler(_response_model(mode) if typed else None, kwargs)
    assert (model is not None) == typed
    assert kwargs == original
    assert all(result[key] == original[key] for key in overrides)
    if not typed and provider in (Provider.MISTRAL, Provider.COHERE):
        assert result == original
    if not typed:
        return
    if provider not in (Provider.GENAI, Provider.BEDROCK, Provider.ANTHROPIC, Provider.PERPLEXITY):
        assert result["messages"] is not messages
    handlers.reask_handler(result, _response(provider, mode, {}), ValueError("answer is required"))
    assert kwargs == original


def _check_json_schema(provider, request, model):
    if provider is Provider.COHERE:
        assert request["response_format"] == {"type": "json_object", "schema": Person.model_json_schema()}
    elif provider is Provider.XAI:
        assert model is Person
        assert request["_xai_json_schema"] == {"name": "Person", "schema": Person.model_json_schema()}
    else:
        fmt = request["response_format"]
        schema = fmt["json_schema"]["schema"]
        assert fmt["type"] == "json_schema" and schema["$defs"]["Address"]["required"] == ["city"]
        assert schema["required"] == (list(Person.model_fields) if provider is Provider.OPENAI else ["name", "address"])


def _check_tools(provider, request, history):
    if provider is Provider.COHERE:
        prompt, _ = request["chat_history" if history else "messages"]
        text = prompt["message" if history else "content"]
        assert all(p in text for p in ("Extract a valid Person", "address", "age"))
        return
    if provider is Provider.XAI:
        spec = request["_xai_tool"]
    else:
        (tool,) = request["tools"]
        assert tool["type"] == "function"
        spec = tool["function"]
    assert spec["name"] == "Person"
    assert sorted(spec["parameters"]["required"]) == ["address", "name"]
    assert spec["parameters"]["properties"].keys() == {"name", "address", "tags", "age"}


@pytest.mark.parametrize(
    "provider", [Provider.OPENAI, Provider.MISTRAL, Provider.WRITER, Provider.XAI, Provider.COHERE]
)
@pytest.mark.parametrize("mode", [Mode.TOOLS, Mode.MD_JSON, Mode.JSON_SCHEMA])
@pytest.mark.parametrize("history", [False, True])
def test_nested_request_and_validated_reply(provider, mode, history):
    require_request_sdk(provider, mode)
    handler = mode_registry.get_handlers(provider, mode)
    options: dict[str, Any] = dict(max_tokens=500, temperature=0.7)
    if history and provider is Provider.COHERE:
        options.update(message="question", chat_history=[{"role": "user", "message": "hello"}])
    else:
        prefix = [{"role": "system", "content": "Be helpful."}] if history else []
        options["messages"] = [*prefix, *turn("question")]
    before = deepcopy(options)
    assert handler.request_handler(None, options) == (None, before)
    model, request = handler.request_handler(Person, options)
    assert options == before and model is not None and issubclass(model, Person)
    assert (request["max_tokens"], request["temperature"]) == (500, 0.7)
    if mode is Mode.JSON_SCHEMA:
        _check_json_schema(provider, request, model)
    elif mode is Mode.TOOLS:
        _check_tools(provider, request, history)
    elif provider is Provider.COHERE:
        prompt = request["message"] if history else request["messages"][-1]["content"]
        assert all(p in prompt for p in ("question", "markdown code block", "Schema:"))
    else:
        system = request["messages"][0]
        assert system["role"] == "system" and "json_schema" in system["content"]
        assert system["content"].startswith("Be helpful.\n\n") == history and '"age"' in system["content"]
    answer = Person.model_validate({"name": "Ada", "age": 37, "address": {"city": "London"}})
    reply = _response(provider, mode, answer.model_dump(), name="Person")
    result = handler.response_parser(reply, model, strict=True)
    assert isinstance(result, Person) and result.model_dump() == answer.model_dump()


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
    assert isinstance(result, DefaultAnswer) and result.answer == 12.0
    # A provider parser must carry both settings through to Pydantic.
    text = _response(provider, mode, {"answer": "4"})
    with pytest.raises(ValidationError):
        parse(provider, mode, text, strict=True)
    assert parse(provider, mode, text, target=Answer, strict=False).answer == 4.0


@wire_cases
def test_reask_after_actual_validation_error(provider, mode):
    reply = _response(provider, mode, {"wrong": "field"})
    with pytest.raises(ValidationError) as error:
        parse(provider, mode, reply)
    assert error.value.errors()[0]["loc"] == ("answer",)
    key = "contents" if provider is Provider.GENAI else "messages"
    history = [] if key == "contents" else [{"role": "user", "content": "Original"}]
    count = len(history)
    require_request_sdk(provider, mode)
    result = handle_reask_kwargs({key: history}, mode, reply, error.value, provider=provider)
    assert len(result[key]) > count
    assert result[key][:count] == history and len(history) == count


@wire_cases
def test_length_limit_precedes_validation(provider, mode):
    """Even a valid object cannot certify that the provider finished the response."""
    from instructor.v2.core.errors import IncompleteOutputException

    reply = _response(provider, mode, {"answer": 4.0}, limited=True)
    with pytest.raises(IncompleteOutputException) as error:
        parse(provider, mode, reply)
    assert error.value.last_completion is reply


def _text_replies(provider, text):
    if provider is Provider.MISTRAL:
        yield chat_completion(content=text)
        return
    yield SimpleNamespace(text=text)
    if provider is Provider.XAI:
        yield SimpleNamespace(content=text)
        yield SimpleNamespace(content=[text])
    else:
        block = SimpleNamespace(type="text", text=text)
        yield SimpleNamespace(message=SimpleNamespace(content=[block]))


def alternate_replies(provider, mode, data):
    text = json.dumps(data)
    if mode is not Mode.TOOLS or provider is not Provider.MISTRAL:
        yield from _text_replies(provider, text)
    if mode is Mode.MD_JSON or (provider is Provider.XAI and mode is Mode.TOOLS):
        yield from _text_replies(provider, f"```json\n{text}\n```")
    if mode is not Mode.TOOLS:
        return
    if provider is Provider.COHERE:
        yield SimpleNamespace(tool_calls=[SimpleNamespace(parameters=data)])
        return
    for args in (data, text):
        call = SimpleNamespace(function=SimpleNamespace(name="Answer", arguments=args))
        reply = SimpleNamespace(tool_calls=[call])
        yield SimpleNamespace(choices=[SimpleNamespace(message=reply)]) if provider is Provider.MISTRAL else reply


@pytest.mark.parametrize("provider", [Provider.COHERE, Provider.MISTRAL, Provider.XAI])
@pytest.mark.parametrize("mode", [Mode.TOOLS, Mode.JSON_SCHEMA, Mode.MD_JSON])
@given(st.integers(-(10**5), 10**5), st.booleans())
def test_sdk_variants_preserve_context(provider, mode, value, strict):
    for reply in alternate_replies(provider, mode, {"answer": value}):
        result = parse(provider, mode, reply, DefaultAnswer, validation_context={"scale": 3}, strict=strict)
        assert isinstance(result, DefaultAnswer) and result.answer == value * 3
        if provider is not Provider.COHERE:  # Cohere attaches the completion in the public retry loop.
            assert vars(result)["_raw_response"] is reply


def _check_missing_payload(provider, mode, handler, content):
    if provider is Provider.XAI:
        errors = {
            Mode.TOOLS: "No tool calls returned",
            Mode.MD_JSON: "Could not extract JSON",
            Mode.JSON_SCHEMA: "Could not parse",
        }
        with pytest.raises(ValueError, match=errors[mode]):
            handler.response_parser(SimpleNamespace(), DefaultAnswer)
    elif mode is Mode.TOOLS:
        reply = chat_completion(content=content if provider is Provider.MISTRAL else None)
        message = "No tool calls found" if provider is Provider.MISTRAL else "No tool calls in Writer"
        with pytest.raises(ResponseParsingError, match=message) as error:
            handler.response_parser(reply, DefaultAnswer)
        assert error.value.raw_response is reply
        assert error.value.mode == (mode.name if provider is Provider.MISTRAL else mode.value)


@pytest.mark.parametrize("provider", [Provider.MISTRAL, Provider.WRITER, Provider.XAI])
@pytest.mark.parametrize("mode", [Mode.TOOLS, Mode.MD_JSON, Mode.JSON_SCHEMA])
def test_direct_reask_with_and_without_tool_calls(provider, mode):
    handler = mode_registry.get_handlers(provider, mode)
    content = '{"answer":"bad"}'
    _check_missing_payload(provider, mode, handler, content)
    hint = "Correct your JSON" if provider is Provider.WRITER and mode is not Mode.TOOLS else "Validation Error"
    tool_calls = [("Answer", {"answer": "bad"})]
    for calls in ([], tool_calls) if mode is Mode.TOOLS else ([],):
        turns = turn("extract")
        kwargs = {"messages": turns}
        raw = sdk_response(provider, calls, text=content)
        result = handler.reask_handler(kwargs, raw, ValueError("bad score"))
        assert result is not kwargs
        if provider is Provider.XAI:  # Public retries isolate this shared legacy list.
            assert result["messages"] is turns
            roles = ["assistant", "user"] if mode is Mode.TOOLS else ["user"]
        else:
            assert len(turns) == 1
            roles = ["assistant", "tool" if calls else "user"]
        assert [row["role"] for row in result["messages"]] == ["user", *roles]
        feedback = result["messages"][-1]["content"]
        assert hint in feedback and "bad score" in feedback
