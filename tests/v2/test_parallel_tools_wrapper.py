"""Parallel requests preserve the declared tool set and return calls in provider order."""

from collections.abc import Iterable
from types import SimpleNamespace as Obj
from typing import Union

import pytest
from hypothesis import given, settings, strategies as st
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel

from instructor import AsyncInstructor, Instructor, Mode, Provider
from instructor.v2.core.patch import patch_v2
from instructor.v2.core.response import handle_response_model
from tests.coverage._openai import chat_completion, tool_call


class Word(BaseModel):
    word: str


class Count(BaseModel):
    count: int


mode = Mode.PARALLEL_TOOLS


@pytest.mark.parametrize("hint", [Iterable[Word], Iterable[Union[Word, Count]], Iterable[Word | Count]])
@settings(max_examples=12)
@given(order=st.lists(st.booleans(), min_size=1, max_size=8))
async def test_parallel_round_trip(asynchronous, hint, order):
    """57f6f027, e919a198, dd382f5f. Repeated and reordered calls each produce one result."""
    single = hint == Iterable[Word]
    expected = [Word(word=str(i)) if single or word else Count(count=i) for i, word in enumerate(order)]
    calls = [tool_call(type(obj).__name__, obj.model_dump(), str(i)) for i, obj in enumerate(expected)]
    raw = chat_completion(tool_calls=calls, finish_reason="tool_calls")
    messages: list[ChatCompletionMessageParam] = [{"role": "user", "content": "extract"}]
    _, request = handle_response_model(hint, mode, messages=messages)

    def send(**kwargs):
        assert kwargs["tools"] == request["tools"]
        names = [tool["function"]["name"] for tool in kwargs["tools"]]
        assert names == (["Word"] if single else ["Word", "Count"])
        return raw

    async def send_async(**kwargs):
        return send(**kwargs)

    if asynchronous:
        remote = AsyncInstructor(None, patch_v2(send_async, Provider.OPENAI, mode), mode=mode)
        parsed, completion = await remote.create_with_completion(tuple(messages), hint)
    else:
        client = Instructor(None, patch_v2(send, Provider.OPENAI, mode), mode=mode)
        parsed, completion = client.create_with_completion(messages, hint)
    assert completion is raw
    assert list(parsed) == expected


@given(st.integers(), st.text(max_size=32))
def test_google_parallel_retry_matches_each_call_and_keeps_signatures(value, text):
    from google.genai import types

    from instructor.v2.providers.genai.handlers import GenAIParallelToolsHandler

    handler = GenAIParallelToolsHandler()
    model, request = handler.prepare_request(Iterable[Word | Count], {"messages": []})
    config = request["config"]
    assert [f.name for f in config.tools[0].function_declarations] == ["Word", "Count"]
    assert config.tool_config.function_calling_config.allowed_function_names == ["Word", "Count"]
    parts = [
        types.Part(text="plan", thought=True),
        types.Part(
            function_call=types.FunctionCall(name="Count", id="a", args={"count": value}), thought_signature=b"sig"
        ),
        types.Part(function_call=types.FunctionCall(name="Word", id="b", args={"word": text})),
    ]
    content = types.Content(role="model", parts=parts)
    response = types.GenerateContentResponse(candidates=[types.Candidate(content=content)])
    assert list(handler.parse_response(response, model)) == [Count(count=value), Word(word=text)]
    previous, correction = handler.handle_reask(request, response, ValueError("invalid"))["contents"][-2:]
    assert previous is content and previous.parts[1].thought_signature == b"sig"
    assert [(p.function_response.name, p.function_response.id) for p in correction.parts] == [
        ("Count", "a"),
        ("Word", "b"),
    ]
    assert request["contents"] == []


def test_google_parallel_requires_one_nonstreamed_candidate():
    from instructor.v2.core.errors import ConfigurationError, ResponseParsingError
    from instructor.v2.providers.genai.handlers import GenAIParallelToolsHandler

    handler = GenAIParallelToolsHandler()
    with pytest.raises(ConfigurationError, match="stream=True"):
        handler.prepare_request(Iterable[Word], {"stream": True})
    model, _ = handler.prepare_request(Iterable[Word], {})
    for candidates in ([], [Obj(content=None)], [Obj(), Obj()]):
        with pytest.raises(ResponseParsingError, match="one Google candidate"):
            handler.parse_response(Obj(candidates=candidates), model)
