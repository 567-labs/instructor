"""41f050c7 (#2135). Sync and async streams must agree on fences and Gemini tool arguments."""

from types import SimpleNamespace

import pytest

from instructor import Mode, Provider
from instructor.dsl.iterable import IterableModel
from instructor.dsl.partial import Partial
from instructor.utils.core import extract_json_from_stream, extract_json_from_stream_async
from instructor.v2.core.registry import mode_registry
from tests._models import User
from tests.coverage._streams import async_items, collect_items


async def test_fenced_json_survives_chunk_boundaries(asynchronous):
    chunks = ["```json\n", '{"name": "Alice",', ' "age": 30}', "\n```"]
    result = extract_json_from_stream_async(async_items(chunks)) if asynchronous else extract_json_from_stream(chunks)
    assert "".join(await collect_items(result, asynchronous)) == '{"name": "Alice", "age": 30}'


@pytest.mark.parametrize("many", [False, True], ids=["partial", "iterable"])
async def test_gemini_tools_streams_the_named_call(monkeypatch, asynchronous, many):
    monkeypatch.setattr("instructor.v2.core.mode._deprecated_modes_warned", set())
    with pytest.warns(DeprecationWarning, match=r"Mode\.GEMINI_TOOLS is deprecated"):
        parser = mode_registry.get_handlers(Provider.GEMINI, Mode.GEMINI_TOOLS).response_parser

    model = IterableModel(User) if many else Partial[User]
    expected = {"name": "Alice", "age": 30}
    call = SimpleNamespace(name=model.__name__, args={"tasks": [expected]} if many else expected)
    content = SimpleNamespace(parts=[SimpleNamespace(function_call=call)])
    events = [SimpleNamespace(candidates=[SimpleNamespace(content=content)])]
    parsed = parser(async_items(events) if asynchronous else iter(events), model, stream=True)
    records = await collect_items(parsed, asynchronous)
    assert [record.model_dump() for record in records] == [expected]
