"""Writer-specific handler behavior not covered by shared compatibility tests."""

from __future__ import annotations

from hypothesis import given, strategies as st
from pydantic import BaseModel

from instructor import Mode, Provider
from instructor.v2.core.registry import mode_registry
from tests._models import User
from tests.coverage._openai import chat_completion, tool_call


class Answer(BaseModel):
    answer: float


@given(st.text(max_size=25))
def test_tools_requests_own_their_function_schema(suffix):
    handler = mode_registry.get_handlers(Provider.WRITER, Mode.TOOLS)
    prepared, first = handler.request_handler(Answer, {"messages": []})
    assert first["tool_choice"] == "auto"
    first["tools"][0]["function"]["parameters"]["required"].append(suffix)
    same, second = handler.request_handler(Answer, {"messages": []})
    assert same is prepared
    assert second["tools"][0]["function"]["parameters"]["required"] == ["answer"]


def test_tools_parse_user_model() -> None:
    response = chat_completion(tool_calls=[tool_call("User", {"name": "Alice", "age": 30})])

    result = mode_registry.get_handlers(Provider.WRITER, Mode.TOOLS).response_parser(response, User)

    assert result == User(name="Alice", age=30)


def test_md_json_parses_nested_codeblock() -> None:
    response = chat_completion(content='```json\n{"name": "Bob", "age": 25}\n```')

    result = mode_registry.get_handlers(Provider.WRITER, Mode.MD_JSON).response_parser(response, User)

    assert result == User(name="Bob", age=25)
