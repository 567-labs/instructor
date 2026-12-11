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


def test_vertex_union_expands_before_declaration_and_parses_with_the_same_registry(monkeypatch):
    from instructor.v2.providers.vertexai import handlers

    monkeypatch.setattr(handlers, "_gm", lambda: Obj(FunctionDeclaration=Obj, Tool=Obj))
    monkeypatch.setattr(
        handlers, "vertexai_process_response", lambda _, model: ([], [handlers._create_vertexai_tool(model)], None)
    )

    def send(**kwargs):
        assert kwargs["tools"] == [handlers._create_vertexai_tool([Word, Count])]
        assert [f.name for f in kwargs["tools"][0].function_declarations] == ["Word", "Count"]
        call = Obj(name="Count", args={"count": 3})
        return Obj(candidates=[Obj(content=Obj(parts=[Obj(function_call=call)]))])

    create = patch_v2(send, Provider.VERTEXAI, mode)
    assert list(create(Iterable[Word | Count], messages=[])) == [Count(count=3)]
