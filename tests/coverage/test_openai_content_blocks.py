"""Offline regressions for text blocks in OpenAI-compatible responses."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest
from hypothesis import given, strategies as st
from openai.types.chat import ChatCompletionMessage
from pydantic import ValidationError

import instructor
from instructor import Mode, Provider
from instructor.v2.core.registry import mode_registry
from tests import openai_http as httpx
from tests.coverage._openai import chat_completion
from tests.coverage._streams import partition
from tests.v2._answers import User


@pytest.mark.parametrize("mode", [Mode.JSON, Mode.JSON_SCHEMA, Mode.MD_JSON])
@given(st.text(max_size=60), st.lists(st.integers(0, 127), max_size=10), st.booleans())
def test_json_response_content_blocks(mode, name, cuts, metadata):
    """422d9f52. Compatible SDK text fragments yield exactly the same result as plain content."""
    document = User(name=name).model_dump_json()
    blocks = []
    for part in partition(document, cuts):
        if metadata:
            blocks.append({"type": "reasoning", "text": '{"name":"decoy"}'})
        blocks.append({"type": "text", "text": part, "thoughtSignature": "sig"})
    original = deepcopy(blocks)
    parse = mode_registry.get_handlers(Provider.DATABRICKS, mode).response_parser
    for content in (document, blocks):
        response = chat_completion()
        response.choices[0].message = ChatCompletionMessage.model_construct(role="assistant", content=content)
        result = parse(response, User, strict=True)
        assert getattr(result, "_raw_response", None) is response and result == User(name=name)
    assert blocks == original


@pytest.mark.parametrize("mode", [Mode.JSON, Mode.JSON_SCHEMA, Mode.MD_JSON])
@pytest.mark.parametrize(
    "content",
    [
        None,
        "",
        [],
        [{"type": "reasoning", "text": '{"name":"Ada"}'}],
        [None, {"type": "text"}, {"type": "text", "text": 1}],
    ],
    ids=["null", "empty-string", "empty-list", "no-text-blocks", "invalid-blocks"],
)
def test_json_response_without_text_still_fails_validation(mode: Mode, content: Any) -> None:
    response = chat_completion()
    response.choices[0].message = ChatCompletionMessage.model_construct(role="assistant", content=content)

    with pytest.raises(ValidationError):
        mode_registry.get_handlers(Provider.DATABRICKS, mode).response_parser(response, User)


def test_databricks_md_json_text_blocks_through_sdk() -> None:
    content = [{"type": "text", "text": '```json\n{"tasks":[{"name":"Ada"}]}\n```', "thoughtSignature": "sig"}]
    payload = chat_completion().model_dump()
    payload["choices"][0]["message"]["content"] = content

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/serving-endpoints/chat/completions"
        return httpx.Response(200, json=payload)

    with httpx.Client(transport=httpx.MockTransport(respond)) as http_client:
        client = instructor.from_provider(
            "databricks/databricks-gemini-3-5-flash",
            mode=Mode.MD_JSON,
            api_key="test-key",
            base_url="https://databricks.example",
            http_client=http_client,
        )
        result = client.create(
            response_model=list[User], messages=[{"role": "user", "content": "Extract Ada"}], max_retries=1
        )

    assert result == [User(name="Ada")]
