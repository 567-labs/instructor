import logging
from copy import deepcopy
from unittest import TestCase

import pytest
from hypothesis import given, strategies as st
from pydantic import BaseModel
from typing_extensions import ReadOnly, TypedDict

from instructor import Mode
from instructor.processing.response import handle_response_model, process_response, process_response_async
from instructor.v2.providers.bedrock.handlers import _prepare_bedrock_converse_kwargs_internal
from tests.coverage._openai import chat_completion
from tests.v2._answers import Value


def test_typed_dict_conversion() -> None:
    class User(TypedDict):
        name: str
        age: int

    _, user_tool_definition = handle_response_model(User)

    class User(BaseModel):
        name: str
        age: int

    _, pydantic_user_tool_definition = handle_response_model(User)
    assert user_tool_definition == pydantic_user_tool_definition


def test_readonly_typed_dict_tool_schema() -> None:
    class Record(TypedDict):
        name: ReadOnly[str]

    _, request = handle_response_model(Record, mode=Mode.TOOLS)
    schema = request["tools"][0]["function"]["parameters"]
    assert schema["properties"]["name"]["type"] == "string"
    assert schema["required"] == ["name"]


@given(st.uuids(), st.text(max_size=20), st.sampled_from([None, "0", "true", "1"]))
async def test_log_visibility_is_independent_of_provider_headers_and_payload(token, header, opt):
    """f3349bf6, e9d5b84c, 65fea6ec. Only explicit opt-in exposes a raw response."""
    secret, answer = f"credential-{token}", f"private-{token}"
    headers = {"Cookie": secret, header: secret}
    raw = chat_completion(content=answer)
    with pytest.MonkeyPatch.context() as env, TestCase().assertLogs("instructor", logging.DEBUG) as logs:
        key = "INSTRUCTOR_LOG_RAW_RESPONSES"
        if opt is None:
            env.delenv(key, raising=False)
        else:
            env.setenv(key, opt)
        _, opts = handle_response_model(Value, messages=[], extra_headers=headers, api_key=secret)
        assert (opts["extra_headers"], opts["api_key"]) == (headers, secret)
        assert process_response(raw, response_model=None, stream=False) is raw
        assert await process_response_async(raw, response_model=None) is raw
    record = next(r for r in logs.records if r.getMessage().startswith("Instructor Request"))
    assert (vars(record)["mode"], vars(record)["response_model"]) == (Mode.TOOLS.value, "Value")
    expected = 2 if opt == "1" else 0
    for entries in (logs.output, [repr(vars(r)) for r in logs.records]):
        assert all(secret not in line for line in entries)
        assert sum(answer in line for line in entries) == expected


@given(
    st.text(min_size=1, max_size=24),
    st.lists(st.tuples(st.sampled_from(["user", "assistant"]), st.text(max_size=24), st.booleans()), max_size=12),
)
def test_bedrock_conversion_is_idempotent_for_native_and_mixed_turns(system, turns):
    native = [{"role": r, "content": [{"text": value}]} for r, value, _ in turns]
    mixed = [{"role": r, "content": [{"text": v}] if wrapped else v} for r, v, wrapped in turns]
    request = {"model": "offline", "messages": [{"role": "system", "content": system}, *mixed]}
    before = deepcopy(request)
    expected = {"modelId": "offline", "system": [{"text": system}], "messages": native}
    convert = _prepare_bedrock_converse_kwargs_internal
    assert convert(request) == expected == convert(expected)
    assert request == before


def test_bedrock_distinguishes_missing_from_invalid_content():
    convert = _prepare_bedrock_converse_kwargs_internal
    for messages in ([], [{"role": "user"}]):
        assert convert({"messages": messages})["messages"] == messages
    with pytest.raises(ValueError, match="Unsupported message content type for Bedrock"):
        convert({"messages": [{"role": "user", "content": 12345}]})
