from __future__ import annotations

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from instructor.v2.core.json import MAX_JSON_EXTRACTION_CHARS, extract_json_from_codeblock, extract_json_from_stream
from instructor.v2.dsl.iterable import IterableModel
from instructor.v2.dsl.partial import Partial
from instructor.v2.providers.anthropic.handlers import AnthropicJSONHandler
from instructor.v2.providers.mistral.handlers import MistralMDJSONHandler
from instructor.v2.providers.openai.handlers import OpenAIMDJSONHandler
from instructor.v2.providers.xai.handlers import XAIMDJSONHandler
from tests._models import Answer
from tests.coverage._streams import collect_chunks, extract_json, parse_stream


def event(content: str) -> SimpleNamespace:
    # Supply the documented text-delta shape for each provider.
    delta = SimpleNamespace(content=content, text=content)
    choices = [SimpleNamespace(delta=delta)]
    return SimpleNamespace(choices=choices, data=SimpleNamespace(choices=choices), delta=delta, text=content)


@pytest.mark.parametrize("fenced", [False, True])
async def test_md_json_grouping_preserves_public_chunks_and_final_selection(fenced, asynchronous):
    handler = OpenAIMDJSONHandler()
    candidates = ['{"value":1}', '{"tasks":[{"value":2}]}']
    payload = "".join(candidates)
    text = f'{{"ignore":1}} ```json\n{payload}\n```' if fenced else payload
    events = [event(char) for char in text]

    for group, single, expected in [
        (False, False, list(payload)),
        (True, False, candidates),
        (True, True, [candidates[-1]]),
    ]:
        assert (
            await collect_chunks(handler, events, asynchronous, single_model=single, _group_candidates=group)
            == expected
        )


@pytest.mark.parametrize(
    "handler", [OpenAIMDJSONHandler(), MistralMDJSONHandler(), XAIMDJSONHandler(), AnthropicJSONHandler()]
)
async def test_single_model_waits_for_the_last_valid_object(handler, asynchronous):
    chunks = ['example {"wrong":true}\n```json\n{"value":1}\n```\n', 'final {"value":', '2} {"unfinished":']
    assert extract_json_from_codeblock("".join(chunks)) == '{"value":2}'
    events = [event(chunk) for chunk in chunks]
    result = await parse_stream(handler, Partial[Answer], iter(events), asynchronous, stream=True)
    assert [item.value for item in result] == [2]


async def test_invalid_final_answer_triggers_validation_and_iterables_keep_all_items(asynchronous):
    handler = OpenAIMDJSONHandler()
    with pytest.raises(ValidationError):
        await parse_stream(handler, Partial[Answer], [event('{"value":1}{"wrong":true}')], asynchronous, stream=True)
    events = [event('[{"value":1}]'), event('[{"value":2}]')]
    items = await parse_stream(handler, IterableModel(Answer), events, asynchronous, stream=True)
    assert items == [Answer(value=1), Answer(value=2)]


async def test_single_model_size_limit_and_incomplete_fallback(asynchronous):
    chunks = ["example ```json\n", '{"value":12']

    assert await extract_json(chunks, asynchronous, single_model=True) == '{"value":12'
    with pytest.raises(ValueError, match="1 MiB"):
        await extract_json([" " * MAX_JSON_EXTRACTION_CHARS, "x"], asynchronous, single_model=True)


@pytest.mark.parametrize("prefix", ['user said {"value":99}', '{"value":99} before the answer'])
async def test_iterable_prefers_fenced_items_over_prose(prefix, asynchronous):
    fence = "```"
    text = prefix + "\n" + fence + 'json\n[{"value":1},{"value":2}]\n' + fence + ' after {"value":88}'
    assert await extract_json(text, asynchronous) == '[{"value":1},{"value":2}]'
    result = await parse_stream(
        OpenAIMDJSONHandler(), IterableModel(Answer), map(event, text), asynchronous, stream=True
    )
    assert result == [Answer(value=1), Answer(value=2)]


def test_fenced_items_are_available_before_consuming_later_chunks():
    fence = "```"
    seen = []

    def chunks():
        seen.append(1)
        yield fence + 'json\n{"value":1}'
        seen.append(2)
        yield '{"value":2}\n' + fence

    result = extract_json_from_stream(chunks())
    assert "".join(next(result) for _ in '{"value":1}') == '{"value":1}'
    assert seen == [1]
    assert "".join(result) == '{"value":2}'
