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
from instructor.v2.core.errors import ConfigurationError
from instructor.v2.core.handler import ModeHandler
from instructor.v2.core.provider_specs import PROVIDER_SPECS
from instructor.v2.core.registry import mode_registry, normalize_mode
from tests.coverage._bedrock import text_response, tool_response
from tests.coverage._openai import chat_completion, function_response, tool_call
from tests.v2._answers import Answer as DefaultAnswer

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


def _response(provider: Provider, mode: Mode, payload: dict[str, Any], *, limited: bool = False) -> Any:
    is_tool = mode in {Mode.TOOLS, Mode.TOOLS_STRICT, Mode.PARALLEL_TOOLS}
    text = json.dumps(payload)
    if mode == Mode.RESPONSES_TOOLS:
        return function_response("test", "Answer", text, status="incomplete" if limited else "completed")
    if mode == Mode.MD_JSON:
        text = f"```json\n{text}\n```"
    if provider == Provider.ANTHROPIC:
        pytest.importorskip("anthropic")
        from anthropic.types import TextBlock

        from tests.coverage._anthropic import message, tool

        block = tool("Answer", payload) if is_tool else TextBlock(type="text", text=text)
        return message(block, stop_reason="max_tokens" if limited else "end_turn")
    if provider == Provider.BEDROCK:
        body = tool_response(payload) if is_tool else text_response(text)
        return dict(body, stopReason="max_tokens" if limited else "end_turn")
    if provider is Provider.GENAI:
        pytest.importorskip("google.genai")
        from google.genai import types

        part = (
            types.Part.from_function_call(name="Answer", args=payload) if is_tool else types.Part.from_text(text=text)
        )
        reason = types.FinishReason.MAX_TOKENS if limited else types.FinishReason.STOP
        return types.GenerateContentResponse(
            candidates=[types.Candidate(content=types.Content(parts=[part]), finish_reason=reason)]
        )
    if provider in (Provider.COHERE, Provider.XAI):
        end = "MAX_TOKENS" if provider == Provider.COHERE else "REASON_MAX_LEN"
        call = SimpleNamespace(parameters=payload) if provider == Provider.COHERE else tool_call("Answer", payload)
        return SimpleNamespace(text=text, tool_calls=[call] if is_tool else [], finish_reason=end if limited else None)
    return chat_completion(
        content=None if is_tool else text,
        tool_calls=[tool_call("Answer", payload)] if is_tool else [],
        finish_reason="length" if limited else None,
    )


@wire_cases
@pytest.mark.parametrize("typed", [False, True])
def test_prepare_request(provider, mode, typed):
    require_request_sdk(provider, mode)
    handlers = mode_registry.get_handlers(provider, mode)
    prepare = handlers.request_handler
    messages = [{"role": "user", "content": "What is 2+2?"}]
    if provider is Provider.COHERE:
        messages.clear()
    kwargs: dict[str, Any] = {"messages": messages}
    if typed and mode in (Mode.TOOLS, Mode.PARALLEL_TOOLS) and provider not in (Provider.GENAI, Provider.BEDROCK):
        kwargs["tool_choice"] = {"type": "any"} if provider is Provider.ANTHROPIC else "none"
    original = deepcopy(kwargs)
    if not typed and provider == Provider.ANTHROPIC and mode == Mode.JSON_SCHEMA:
        with pytest.raises(ConfigurationError, match="requires a `response_model`"):
            prepare(None, kwargs)
        return
    model, result = prepare(_response_model(mode) if typed else None, kwargs)
    assert (model is not None) == typed
    assert kwargs == original
    if not typed and provider in (Provider.MISTRAL, Provider.COHERE):
        assert result == original
    if "tool_choice" in original:
        assert result["tool_choice"] == original["tool_choice"]
    if typed:
        if provider not in (Provider.GENAI, Provider.BEDROCK, Provider.ANTHROPIC, Provider.PERPLEXITY):
            assert result["messages"] is not messages
        handlers.reask_handler(result, _response(provider, mode, {}), ValueError("answer is required"))
        assert kwargs == original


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


def alternate_replies(provider, mode, data):
    text = json.dumps(data)
    fenced = f"```json\n{text}\n```"
    if provider is Provider.COHERE:
        for value in (text, fenced) if mode is Mode.MD_JSON else (text,):
            yield SimpleNamespace(text=value)
            block = SimpleNamespace(type="text", text=value)
            yield SimpleNamespace(message=SimpleNamespace(content=[block]))
        if mode is Mode.TOOLS:
            yield SimpleNamespace(tool_calls=[SimpleNamespace(parameters=data)])
    if provider is Provider.XAI:
        yield SimpleNamespace(text=text)
        yield SimpleNamespace(content=text)
        yield SimpleNamespace(content=[text])
        if mode is not Mode.JSON_SCHEMA:
            yield SimpleNamespace(text=fenced)
    if provider is Provider.MISTRAL and mode is not Mode.TOOLS:
        for value in (text, fenced) if mode is Mode.MD_JSON else (text,):
            yield chat_completion(content=value)
    if provider in (Provider.MISTRAL, Provider.XAI) and mode is Mode.TOOLS:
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
