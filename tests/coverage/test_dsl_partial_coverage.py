import json
import typing
from collections.abc import AsyncGenerator, Callable
from concurrent.futures import ThreadPoolExecutor
from enum import Enum
from threading import Barrier
from typing import Any, Optional, Union, cast

import pytest
from hypothesis import given, strategies as st
from pydantic import BaseModel, create_model

import instructor.v2.dsl.partial as partial_module
from instructor.v2.dsl.json_tracker import JsonCompleteness
from instructor.v2.dsl.partial import Partial, PartialBase, _build_partial_object, _unwrap_optional_base_model
from tests.coverage._streams import async_items, partial_api, stream


class State(str, Enum):
    READY = "ready"
    PENDING = "pending"


class Item(BaseModel):
    number: int
    state: State


class Envelope(BaseModel):
    optional_note: Optional[str]
    metadata: dict[str, Union[str, int]]
    featured: Item
    items: list[Item]


class LooseEnvelope(BaseModel):
    metadata: dict
    values: typing.List  # noqa: UP006
    counts: list[int]


def test_partial_parser_accepts_non_trailing_string_mode() -> None:
    model = partial_api(Item).get_partial_model()
    item = partial_module.process_potential_object('{"number": 7', True, model)
    assert item.number == 7
    assert item.state is None


class TextChunk:
    def __init__(self, value: str) -> None:
        self.value = value

    def __str__(self) -> str:
        return self.value


class UnprintableChunk:
    def __str__(self) -> str:
        raise ValueError("cannot render chunk")


def test_optional_base_model_unwrap_rejects_optional_scalars() -> None:
    assert _unwrap_optional_base_model(Optional[int]) is None


def test_partial_builder_validates_complete_nested_values_and_keeps_open_values() -> None:
    tracker = JsonCompleteness()
    tracker.analyze(
        '{"optional_note":null,"metadata":{"source":"stream","attempt":2},'
        '"featured":{"number":"7","state":"ready"},'
        '"items":[{"number":"8","state":"pending"},'
        '{"number":"9","state":"rea'
    )

    result = _build_partial_object(
        {
            "optional_note": None,
            "metadata": {"source": "stream", "attempt": 2},
            "featured": {"number": "7", "state": "ready"},
            "items": [{"number": "8", "state": "pending"}, {"number": "9", "state": "rea"}],
        },
        Envelope,
        tracker,
        "",
    )

    assert result.optional_note is None
    assert result.metadata == {"source": "stream", "attempt": 2}
    assert result.featured == Item(number=7, state=State.READY)
    assert result.items[0] == Item(number=8, state=State.PENDING)
    # Open (incomplete) list items are recursed into partial model instances,
    # consistent with how a singular open nested field is handled (see
    # test_partial_builder_recurses_into_open_nested_model_and_handles_scalars):
    # unvalidated/partial values are kept, but the item stays a typed instance
    # instead of degrading to a raw dict.
    assert isinstance(result.items[1], Item)
    assert result.items[1].number == "9"
    assert result.items[1].state == "rea"


def test_partial_builder_recurses_into_open_nested_model_and_handles_scalars() -> None:
    tracker = JsonCompleteness()
    tracker.analyze('{"featured":{"number":"12","state":"pen')

    result = _build_partial_object({"featured": {"number": "12", "state": "pen"}}, Envelope, tracker, "")

    assert result.featured.number == "12"
    assert result.featured.state == "pen"
    assert result.optional_note is None
    assert result.metadata is None
    assert result.items is None
    assert _build_partial_object(None, Envelope, tracker, "") is None
    assert _build_partial_object("still streaming", Envelope, tracker, "") == ("still streaming")


@given(st.lists(st.text(max_size=20), max_size=8), st.lists(st.integers(), max_size=8))
def test_partial_builder_preserves_bare_containers_and_complete_scalar_items(values, counts):
    """189c1538. Both typing.List and list[int] survive partial construction."""
    data = {"metadata": {"source": "stream"}, "values": values, "counts": counts}
    tracker = JsonCompleteness()
    tracker.analyze(json.dumps(data))
    assert _build_partial_object(data, LooseEnvelope, tracker, "").model_dump() == data


class Named(BaseModel):
    name: str


class DefaultChild(BaseModel):
    value: Optional[int] = None


class DefaultParent(BaseModel):
    name: str
    child: DefaultChild = DefaultChild(value=7)


class FixedTuple(BaseModel):
    items: tuple[Named, int]


class VariadicTuple(BaseModel):
    items: tuple[Named, ...]


def _last_partial(model: type[BaseModel], chunks: list[str]) -> Any:
    return list(partial_api(model).model_from_chunks(chunks))[-1]


def test_partial_missing_nested_model_uses_declared_default() -> None:
    assert _last_partial(DefaultParent, ['{"name":"a']).child == DefaultChild(value=7)


@pytest.mark.parametrize(
    ("model", "chunks", "expected"),
    [
        (FixedTuple, ['{"items":[{"name":"a"},', "3"], (Named(name="a"), 3)),
        (VariadicTuple, ['{"items":[{"name":"a"},{"name":"b'], (Named(name="a"), Named(name="b"))),
    ],
    ids=["fixed", "variadic"],
)
def test_partial_tuple_snapshot_builds_models(
    model: type[BaseModel], chunks: list[str], expected: tuple[Any, ...]
) -> None:
    items = _last_partial(model, chunks).items

    assert isinstance(items, tuple)
    assert items == expected
    assert type(items[0]) is Named


class TestStream:
    async def test_null_and_unprintable_chunks_are_skipped(self, asynchronous):
        first = '{"optional_note":"live","metadata":{"source":"stream"},'
        last = '"featured":{"number":1,"state":"ready"},"items":[{"number":2,"state":"pending"}]}'
        chunks = [None, UnprintableChunk(), first, TextChunk(last)]
        early, final = [v async for v in stream(Envelope, chunks, asynchronous)]
        assert (early.optional_note, early.metadata) == ("live", {"source": "stream"})
        assert final == Envelope.model_validate_json(first + last)

    async def test_empty_incomplete_and_unbound(self, asynchronous, monkeypatch):
        api = partial_api(Envelope)

        async def run(*chunks: str):
            if asynchronous:
                return [v async for v in api.model_from_chunks_async(async_items(chunks))]
            return list(api.model_from_chunks(chunks))

        assert await run() == []
        (early,) = await run('{"optional_note":"open')
        assert early.optional_note == "open"
        monkeypatch.setattr(api, "_original_model", None)
        (one,) = await run(
            '{"optional_note":"complete","metadata":{},"featured":{"number":1,"state":"ready"},"items":[]}'
        )
        assert one.optional_note == "complete"

    async def test_both_extractor_interfaces(self, asynchronous):
        chunks = ['{"number":1,', '"state":"ready"}']
        events = ["payload:" + x for x in chunks]

        def extract(values):
            for item in values:
                yield item.removeprefix("payload:")

        async def async_extract(values):
            async for item in values:
                yield item.removeprefix("payload:")

        api = partial_api(Item)
        for name in ("extract_json", "from_streaming_response"):
            method = getattr(api, name + ("_async" if asynchronous else ""))

            async def run(extractor, method=method):
                if asynchronous:
                    return [v async for v in method(async_items(events), extractor)]
                return list(method(events, extractor))

            with pytest.raises(ValueError, match="stream_extractor is required"):
                await run(None)
            result = await run(async_extract if asynchronous else extract)
            if name == "extract_json":
                assert result == chunks
            else:
                assert len(result) == len(chunks)
                assert result[-1] == Item(number=1, state=State.READY)


async def test_async_responses_extractor_ignores_unhandled_events() -> None:
    from openai.types.responses import ResponseFunctionCallArgumentsDeltaEvent, ResponseReasoningSummaryTextDeltaEvent

    from instructor.v2.core.mode import Mode

    async def events() -> AsyncGenerator[Any, None]:
        yield ResponseReasoningSummaryTextDeltaEvent(
            delta="thinking",
            item_id="reasoning-1",
            output_index=0,
            sequence_number=1,
            summary_index=0,
            type="response.reasoning_summary_text.delta",
        )
        yield object()
        yield ResponseFunctionCallArgumentsDeltaEvent(
            delta='{"ok":true}',
            item_id="call-1",
            output_index=1,
            sequence_number=2,
            type="response.function_call_arguments.delta",
        )

    assert [chunk async for chunk in PartialBase.extract_json_async(events(), Mode.RESPONSES_TOOLS)] == ['{"ok":true}']


def test_partial_rejects_direct_use_and_wraps_a_recursive_model() -> None:
    with pytest.raises(TypeError, match="Cannot instantiate abstract Partial class"):
        cast(Callable[[], object], Partial)()

    with pytest.raises(TypeError, match="Cannot subclass .*Partial"):
        type("InvalidPartial", (cast(type, Partial),), {})

    class RecursiveNode(BaseModel):
        child: "RecursiveNode"

    RecursiveNode.model_rebuild()
    schema = Partial[RecursiveNode].model_json_schema()

    assert schema["$defs"]["PartialRecursiveNode"]["properties"]["child"] == {"$ref": "#/$defs/RecursiveNode"}
    assert schema["$defs"]["RecursiveNode"]["properties"]["child"] == {"$ref": "#/$defs/RecursiveNode"}


@given(st.integers(2, 4), st.booleans())
def test_partial_processing_isolated_between_threads(workers, optional):
    """d9aa592a. Compiling the same child in sibling threads must not look like recursion."""
    models = [create_model(f"Parent{i}", items=(list[Item], ...)) for i in range(workers)]
    barrier = Barrier(workers)
    wrap = partial_module._make_partial_type

    def simultaneous(model, *, make_fields_optional=False):
        if model is Item:
            barrier.wait(timeout=5)
        return wrap(model, make_fields_optional=make_fields_optional)

    with pytest.MonkeyPatch.context() as patch, ThreadPoolExecutor(max_workers=workers) as pool:
        patch.setattr(partial_module, "_make_partial_type", simultaneous)
        jobs = [pool.submit(wrap, model, make_fields_optional=optional) for model in models]
        for job in jobs:
            child = job.result().model_json_schema()["$defs"]["PartialItem"]
            assert ("required" not in child) == optional


@given(st.integers(1, 4))
def test_shared_model_graph_compiles_each_child_once(depth):
    """Two distinct parents pointing to the same child must reuse its partial type."""
    child = Item
    for level in range(depth):
        left = create_model(f"Left{level}", item=(child, ...))
        right = create_model(f"Right{level}", item=(child, ...))
        child = create_model(f"Branch{level}", left=(left, ...), right=(right, ...))
    branch = Partial[child]
    for _ in range(depth):
        left, right = [field.annotation for field in branch.model_fields.values()]
        branch = left.model_fields["item"].annotation
        assert branch is right.model_fields["item"].annotation
    assert issubclass(branch, Item) and branch is not Item
