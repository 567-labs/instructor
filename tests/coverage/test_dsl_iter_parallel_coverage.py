from __future__ import annotations

import json
from collections.abc import AsyncGenerator, Generator, Iterable
from types import GenericAlias
from typing import Any, Union, cast

import pytest
from hypothesis import given, strategies as st
from openai.types.chat import ChatCompletion
from pydantic import BaseModel, ValidationError, ValidationInfo, field_validator

from instructor.v2.core.errors import IncompleteOutputException, ResponseParsingError
from instructor.v2.core.mode import Mode
from instructor.v2.dsl.iterable import IterableBase, IterableModel
from instructor.v2.dsl.parallel import (
    AnthropicParallelModel,
    ParallelBase,
    ParallelModel,
    VertexAIParallelModel,
    get_types_array,
    handle_anthropic_parallel_model,
    handle_parallel_model,
    is_union_type,
)
from tests.coverage._openai import chat_completion, tool_call
from tests.coverage._streams import async_items, collect_items, partial_api


class EmailJob(BaseModel):
    address: str
    attempts: int = 1

    @field_validator("address")
    @classmethod
    def check_domain(cls, value: str, info: ValidationInfo) -> str:
        domain = (info.context or {}).get("domain")
        if domain and not value.endswith(f"@{domain}"):
            raise ValueError(f"address must use {domain}")
        return value


class SmsJob(BaseModel):
    number: str


class EmailIterable(IterableBase):
    task_type = EmailJob


class UnionIterable(IterableBase):
    task_type = Union[EmailJob, SmsJob]


def extract_deltas(completion: Iterable[Any]) -> Generator[str, None, None]:
    for event in completion:
        yield event["delta"]


async def extract_deltas_async(completion: AsyncGenerator[dict[str, str], None]) -> AsyncGenerator[str, None]:
    async for event in completion:
        yield event["delta"]


def tool_response(*calls: tuple[str, str]) -> ChatCompletion:
    return chat_completion(
        tool_calls=[tool_call(name, arguments, f"call-{index}") for index, (name, arguments) in enumerate(calls)],
        finish_reason="tool_calls",
    )


async def emails(chunks, asynchronous, whole_lists=False):
    events = [{"delta": part} for part in chunks]
    context = {"domain": "example.test"}
    if asynchronous:
        parser = EmailIterable.tasks_from_task_list_chunks_async if whole_lists else None
        source = EmailIterable.from_streaming_response_async(
            async_items(events), extract_deltas_async, parser, context=context
        )
        return [item async for item in source]
    parse = EmailIterable.tasks_from_task_list_chunks if whole_lists else None
    return list(EmailIterable.from_streaming_response(events, extract_deltas, parse, context=context))


@pytest.mark.parametrize("whole", [True, False])
async def test_iterable_custom_parsers_keep_order_and_receive_context(asynchronous, whole):
    first, last = EmailJob(address="a@example.test", attempts=2), EmailJob(address="b@example.test")
    doc = json.dumps({"tasks": [first.model_dump(), {"address": last.address}]})
    chunks = ["", '{"tasks":[]}', doc] if whole else list(doc)
    assert await emails(chunks, asynchronous, whole) == [first, last]
    with pytest.raises(ValidationError, match="must use example.test"):
        await emails(['{"tasks":[{"address":"a@other.test"}]}'], asynchronous, whole)


@pytest.mark.parametrize("chunk,error", [("not-json", json.JSONDecodeError), ('{"items":[]}', KeyError)])
async def test_custom_list_parser_rejects_malformed_envelopes(chunk, error, asynchronous):
    with pytest.raises(error):
        await emails([chunk], asynchronous, True)


@pytest.mark.parametrize("model", [EmailIterable, partial_api(EmailJob)], ids=["iterable", "partial"])
@pytest.mark.parametrize("method", ["from_streaming_response", "extract_json"])
async def test_custom_stream_extractor_is_required_and_preserves_order(model, method, asynchronous):
    read = getattr(model, method + ("_async" if asynchronous else ""))
    with pytest.raises(ValueError, match="stream_extractor is required"):
        await collect_items(read(async_items([]) if asynchronous else [], stream_extractor=None), asynchronous)

    chunks = ['{"address":"a@', 'example.test"}']
    events = [{"delta": part} for part in chunks]
    parsed = read(async_items(events), extract_deltas_async) if asynchronous else read(events, extract_deltas)
    result = await collect_items(parsed, asynchronous)
    if method == "extract_json":
        assert result == chunks
    else:
        assert len(result) == (1 if model is EmailIterable else len(chunks))
        assert result[-1] == EmailJob(address="a@example.test")


def test_iterable_union_parser_tries_each_model_and_reports_invalid_payload() -> None:
    assert UnionIterable.extract_cls_task_type('{"address": "a@example.test"}') == (EmailJob(address="a@example.test"))
    assert UnionIterable.extract_cls_task_type('{"number": "+15550001111"}') == (SmsJob(number="+15550001111"))
    with pytest.raises(ValueError, match="Failed to extract task type"):
        UnionIterable.extract_cls_task_type('{"unknown": true}')


def test_iterable_object_scanner_ignores_escaped_quotes_and_braces_in_strings() -> None:
    task_json, remaining = IterableBase.get_object(
        r'{"address": "first\"{tag}@example.test"}, {"number": "+15550001111"}', 0
    )

    assert task_json is not None
    assert json.loads(task_json) == {"address": 'first"{tag}@example.test'}
    assert json.loads(remaining) == {"number": "+15550001111"}


def test_iterable_model_supports_custom_names_union_names_and_forward_refs() -> None:
    named = IterableModel(EmailJob, name="QueuedEmail", description="Queued email jobs")
    union = IterableModel(cast(type[BaseModel], Union[EmailJob, SmsJob]))
    forward_ref = IterableModel(cast(type[BaseModel], "EmailJob"))

    assert named.__name__ == "IterableQueuedEmail"
    assert named.__doc__ == "Queued email jobs"
    assert union.__name__ == "IterableEmailJobOrSmsJob"
    assert forward_ref.__name__ == "IterableEmailJob"
    assert forward_ref.model_fields["tasks"].annotation == list["EmailJob"]
    forward_ref.model_rebuild(_types_namespace={"EmailJob": EmailJob})
    assert list(forward_ref.tasks_from_chunks(['{"tasks":[{"address":"a@b"}]}'])) == [EmailJob(address="a@b")]
    with pytest.raises(ValidationError, match="address must use"):
        forward_ref.extract_cls_task_type('{"address":"a@b"}', context={"domain": "c"})


def test_parallel_base_validates_real_tool_calls_context_and_strictness() -> None:
    model = ParallelBase(EmailJob, SmsJob)
    response = tool_response(
        ("EmailJob", '{"address": "a@example.test", "attempts": 2}'), ("SmsJob", '{"number": "+15550001111"}')
    )
    assert list(
        model.from_response(response, mode=Mode.TOOLS, validation_context={"domain": "example.test"}, strict=True)
    ) == [EmailJob(address="a@example.test", attempts=2), SmsJob(number="+15550001111")]

    with pytest.raises(ValidationError):
        list(
            model.from_response(
                tool_response(("EmailJob", '{"address": "a@other.test"}')),
                mode=Mode.TOOLS,
                validation_context={"domain": "example.test"},
            )
        )
    with pytest.raises(ValidationError):
        list(
            model.from_response(
                tool_response(("EmailJob", '{"address": "a@example.test", "attempts": "2"}')),
                mode=Mode.TOOLS,
                strict=True,
            )
        )
    with pytest.raises(ResponseParsingError, match="No choices"):
        model.from_response(object(), mode=Mode.TOOLS)
    with pytest.raises(ResponseParsingError, match="MissingJob"):
        list(model.from_response(tool_response(("MissingJob", "{}")), mode=Mode.TOOLS))


def test_parallel_base_requires_at_least_one_model() -> None:
    with pytest.raises(AssertionError, match="At least one model is required"):
        ParallelBase()


@given(models=st.lists(st.sampled_from([EmailJob, SmsJob]), min_size=1, unique=True))
def test_parallel_type_hints_name_exactly_the_available_tools(models):
    """f41b8e49. Reject non-iterable annotations before registering any tool."""
    item = models[0] if len(models) == 1 else models[0] | models[1]
    hint = Iterable[item]
    names = [model.__name__ for model in models]
    assert get_types_array(hint) == tuple(models)
    assert is_union_type(hint) == (len(models) > 1)
    assert not is_union_type(Iterable)
    assert [tool["function"]["name"] for tool in handle_parallel_model(hint)] == names
    assert [tool["name"] for tool in handle_anthropic_parallel_model(hint)] == names
    for factory in (ParallelModel, VertexAIParallelModel, AnthropicParallelModel):
        assert list(factory(hint).registry) == names
    for invalid in (list[item], item, Iterable, GenericAlias(Iterable, ())):
        with pytest.raises(TypeError, match="Model should be with Iterable"):
            get_types_array(invalid)


def test_dataclass_items_validate_when_received_in_separate_fragments() -> None:
    from dataclasses import dataclass

    from instructor.v2.core.response_model import prepare_response_model

    @dataclass
    class Point:
        x: int
        y: int

    items = cast(Any, prepare_response_model(Iterable[Point]))
    chunks = ['{"tasks":[{"x":"3",', '"y":4},{"x":1,"y":2}]}']
    assert list(items.tasks_from_chunks(chunks)) == [Point(3, 4), Point(1, 2)]


@given(st.text(max_size=20))
def test_direct_parallel_parser_rejects_parseable_but_truncated_calls(number):
    reply = chat_completion(tool_calls=[tool_call("SmsJob", {"number": number})], finish_reason="length")
    with pytest.raises(IncompleteOutputException) as error:
        ParallelBase(SmsJob).from_response(reply, Mode.TOOLS)
    assert error.value.last_completion is reply
