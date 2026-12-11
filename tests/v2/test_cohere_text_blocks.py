"""Parse complete Cohere V2 text without discarding later content blocks."""

from __future__ import annotations

from typing import Any

import pytest
from hypothesis import given, strategies as st

from instructor import Mode, OpenAISchema, Provider
from instructor.core.exceptions import ResponseParsingError
from tests.coverage._streams import partition

cohere = pytest.importorskip("cohere", minversion="5.17.0")


class Answer(OpenAISchema):
    answer: str


MODES = [Mode.TOOLS, Mode.JSON_SCHEMA, Mode.MD_JSON]


def thinking_block(text: str):
    model = cohere.ThinkingAssistantMessageResponseContentItem
    field = "thinking" if "thinking" in model.model_fields else "value"
    return model.model_validate({field: text})


def response_with_blocks(blocks: list[Any] | None) -> cohere.ChatResponse:
    return cohere.ChatResponse(
        id="cohere-text-blocks", finish_reason="COMPLETE", message=cohere.AssistantMessageResponse(content=blocks)
    )


@pytest.mark.parametrize("mode", MODES)
@given(st.text(max_size=60), st.lists(st.integers(0, 127), max_size=10), st.booleans(), st.booleans())
def test_parse_all_text_blocks(mode, value, cuts, fenced, thinking):
    """422d9f52. Fragments, even across fences, form one answer. Thinking is never JSON."""
    text = Answer(answer=value).model_dump_json()
    if fenced and mode is not Mode.JSON_SCHEMA:
        text = f"```json\n{text}\n```"
    blocks: list[Any] = []
    for part in partition(text, cuts):
        if thinking:
            blocks.append(thinking_block('{"answer":"decoy"}'))
        blocks.append(cohere.TextAssistantMessageResponseContentItem(text=part))
    for response in (response_with_blocks(blocks), cohere.NonStreamedChatResponse(text=text, finish_reason="COMPLETE")):
        original = response.model_dump()
        assert Answer.from_response(response, mode=mode, provider=Provider.COHERE).answer == value
        assert response.model_dump() == original


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("blocks", [None, [], [thinking_block("reasoning")]])
def test_response_without_text_remains_an_error(mode: Mode, blocks: list[Any] | None) -> None:
    response = response_with_blocks(blocks)

    with pytest.raises(ResponseParsingError) as exc_info:
        Answer.from_response(response, mode=mode, provider=Provider.COHERE)

    assert exc_info.value.raw_response is response
