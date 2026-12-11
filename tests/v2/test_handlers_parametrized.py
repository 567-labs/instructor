"""Exercise every declared provider/mode using its wire format, without API calls."""

from __future__ import annotations

import json
from collections.abc import Iterable
from copy import deepcopy
from types import SimpleNamespace
from typing import Any, cast

import pytest
from pydantic import ValidationError

from instructor import Mode, Provider
from instructor.processing import handle_reask_kwargs
from instructor.processing.function_calls import ResponseSchema
from instructor.v2.core.errors import ConfigurationError
from instructor.v2.core.registry import mode_registry
from tests.coverage._bedrock import text_response, tool_response
from tests.coverage._openai import chat_completion, tool_call
from tests.v2.provider_matrix import PROVIDER_HANDLER_MODES

pytestmark = pytest.mark.parametrize(
    "provider,mode",
    [
        pytest.param(provider, mode, id=f"{provider.value}-{mode.value}")
        for provider, modes in PROVIDER_HANDLER_MODES.items()
        for mode in modes
    ],
)


class Answer(ResponseSchema):
    """Simple answer model for handler tests."""

    answer: float


GOOGLE = {
    Provider.GENAI: ("google.genai",),
    Provider.GEMINI: ("google.genai", "google.generativeai", "google.ai.generativelanguage"),
    Provider.VERTEXAI: ("vertexai",),
}


def require_request_sdk(provider, mode):
    for module in GOOGLE.get(provider, ()):
        pytest.importorskip(module)
    if provider == Provider.MISTRAL and mode == Mode.JSON_SCHEMA:
        pytest.importorskip("mistralai")


def _response_model(mode: Mode) -> Any:
    return Iterable[Answer] if mode == Mode.PARALLEL_TOOLS else Answer


def _google_call(payload, text, finish):
    call = SimpleNamespace(name="Answer", args=payload)
    part = SimpleNamespace(function_call=call)
    candidate = SimpleNamespace(content=SimpleNamespace(parts=[part]), finish_reason=finish)
    return SimpleNamespace(candidates=[candidate], parts=[part], text=text)


def _response(provider: Provider, mode: Mode, payload: dict[str, Any], *, limited: bool = False) -> Any:
    is_tool = mode in {Mode.TOOLS, Mode.TOOLS_STRICT, Mode.PARALLEL_TOOLS}
    text = json.dumps(payload)
    if mode == Mode.RESPONSES_TOOLS:
        item = SimpleNamespace(type="function_call", name="Answer", call_id="call", arguments=text)
        return SimpleNamespace(output=[item], status="incomplete" if limited else "completed")
    if mode == Mode.MD_JSON and provider != Provider.VERTEXAI:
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
    if provider == Provider.GENAI:
        pytest.importorskip("google.genai")
        from google.genai import types

        part = (
            types.Part.from_function_call(name="Answer", args=payload) if is_tool else types.Part.from_text(text=text)
        )
        reason = types.FinishReason.MAX_TOKENS if limited else types.FinishReason.STOP
        return types.GenerateContentResponse(
            candidates=[types.Candidate(content=types.Content(parts=[part]), finish_reason=reason)]
        )
    if provider in {Provider.GEMINI, Provider.VERTEXAI}:
        return _google_call(payload, text, "MAX_TOKENS" if limited else "STOP")
    if provider in (Provider.COHERE, Provider.XAI):
        end = "MAX_TOKENS" if provider == Provider.COHERE else "REASON_MAX_LEN"
        call = SimpleNamespace(parameters=payload) if provider == Provider.COHERE else tool_call("Answer", payload)
        return SimpleNamespace(text=text, tool_calls=[call] if is_tool else [], finish_reason=end if limited else None)
    return chat_completion(
        content=None if is_tool else text,
        tool_calls=[tool_call("Answer", payload)] if is_tool else [],
        finish_reason="length" if limited else None,
    )


@pytest.mark.parametrize("typed", [False, True])
def test_prepare_request(provider, mode, typed):
    require_request_sdk(provider, mode)
    prepare = mode_registry.get_handlers(provider, mode).request_handler
    messages = [{"role": "user", "content": "What is 2+2?"}]
    kwargs: dict[str, Any] = {"messages": messages}
    if typed and mode in (Mode.TOOLS, Mode.PARALLEL_TOOLS) and provider not in (*GOOGLE, Provider.BEDROCK):
        kwargs["tool_choice"] = {"type": "any"} if provider is Provider.ANTHROPIC else "none"
    original = deepcopy(kwargs)
    if not typed and provider == Provider.ANTHROPIC and mode == Mode.JSON_SCHEMA:
        with pytest.raises(ConfigurationError, match="requires a `response_model`"):
            prepare(None, kwargs)
        return
    model, result = prepare(_response_model(mode) if typed else None, kwargs)
    assert (model is not None) == typed
    assert kwargs == original
    if "tool_choice" in original:
        assert result["tool_choice"] == original["tool_choice"]


def parse(provider, mode, reply):
    model = _response_model(mode)
    if provider == Provider.VERTEXAI and mode == Mode.PARALLEL_TOOLS:
        from instructor.v2.providers.vertexai.parallel import VertexAIParallelModel

        model = cast(Any, VertexAIParallelModel(model))
    result = mode_registry.get_handlers(provider, mode).response_parser(reply, model)
    if mode == Mode.PARALLEL_TOOLS:
        (result,) = result
    return result


def test_parse_response(provider, mode):
    reply = _response(provider, mode, {"answer": 4.0})
    result = parse(provider, mode, reply)
    assert isinstance(result, Answer) and result.answer == 4.0


def test_reask_after_actual_validation_error(provider, mode):
    reply = _response(provider, mode, {"wrong": "field"})
    with pytest.raises(ValidationError) as error:
        parse(provider, mode, reply)
    assert error.value.errors()[0]["loc"] == ("answer",)
    key = "contents" if provider in GOOGLE else "messages"
    history = [] if key == "contents" else [{"role": "user", "content": "Original"}]
    count = len(history)
    require_request_sdk(provider, mode)
    result = handle_reask_kwargs({key: history}, mode, reply, error.value, provider=provider)
    assert len(result[key]) > count
    assert result[key][:count] == history and len(history) == count


def test_length_limit_precedes_validation(provider, mode):
    """Even a valid object cannot certify that the provider finished the response."""
    from instructor.v2.core.errors import IncompleteOutputException

    reply = _response(provider, mode, {"answer": 4.0}, limited=True)
    with pytest.raises(IncompleteOutputException) as error:
        parse(provider, mode, reply)
    assert error.value.last_completion is reply
