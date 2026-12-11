"""A caller can reuse the same history after both preparation and correction."""

from collections.abc import Iterable
from copy import deepcopy
from unittest.mock import Mock

import pytest
from hypothesis import given, strategies as st
from pydantic import BaseModel

from instructor.v2.core.provider_specs import PROVIDER_SPECS
from instructor.v2.core.providers import Mode, Provider
from instructor.v2.core.registry import mode_registry
from instructor.v2.core.retry import retry_sync_v2
from instructor.v2.providers.openai.handlers import OPENAI_COMPAT_PROVIDERS
from tests.coverage._openai import chat_completion, tool_call


class Answer(BaseModel):
    name: str
    age: int


PROVIDERS = (*OPENAI_COMPAT_PROVIDERS, Provider.MISTRAL, Provider.COHERE, Provider.WRITER, Provider.XAI)
PAIRS = [(provider, mode) for provider in PROVIDERS for mode in PROVIDER_SPECS[provider].supported_modes]


def reply(**fields):
    return chat_completion(content="stub", tool_calls=[tool_call("Answer", fields)], usage=True)


@pytest.mark.parametrize(("provider", "mode"), PAIRS)
def test_chat_handlers_preserve_input_before_and_after_reask(provider, mode):
    turns = [{"role": "user", "content": "hi"}]
    original = deepcopy(turns)
    model = Iterable[Answer] if mode is Mode.PARALLEL_TOOLS else Answer
    handlers = mode_registry.get_handlers(provider, mode)
    _, request = handlers.request_handler(model, {"model": "test", "messages": turns})
    assert request["messages"] is not turns and turns == original
    handlers.reask_handler(request, reply(name="Ada"), ValueError("age is required"))
    assert turns == original


@given(st.text(max_size=32), st.integers(0, 130))
def test_retry_preserves_caller_and_repairs_missing_field(name, age):
    """47fdb2ca (#2417). A reask must replay the failed call without changing the original history."""
    original = [{"role": "user", "content": f"{name} is {age} years old"}]
    turns = deepcopy(original)
    expected = Answer(name=name, age=age)
    send = Mock(side_effect=[reply(name=name), reply(**expected.model_dump())])
    handlers = mode_registry.get_handlers(Provider.OPENAI, Mode.TOOLS)
    model, options = handlers.request_handler(Answer, {"model": "test", "messages": turns})
    result = retry_sync_v2(send, model, Provider.OPENAI, Mode.TOOLS, None, 2, (), options, True)
    assert isinstance(result, Answer) and result.model_dump() == expected.model_dump()
    assert send.call_count == 2 and send.call_args.kwargs["messages"][-1]["tool_call_id"] == "call_1"
    assert turns == original


@pytest.mark.parametrize("model", [Answer, None])
@given(text=st.text(min_size=1, max_size=32), system=st.booleans(), parts=st.booleans())
def test_gemini_conversion_is_repeatable_including_hoisted_system_parts(model, text, system, parts):
    """03bf7803 (#2716). Injection and conversion must both leave the source list untouched."""
    turns = [{"role": "user", "content": [{"type": "text", "text": text}] if parts else text}]
    if system:
        turns.insert(0, {"role": "system", "content": "policy"})
    original = deepcopy(turns)
    prepare = mode_registry.get_handlers(Provider.GEMINI, Mode.MD_JSON).request_handler
    first = deepcopy(prepare(model, {"messages": turns})[1]["contents"])
    assert first == prepare(model, {"messages": turns})[1]["contents"] and turns == original
