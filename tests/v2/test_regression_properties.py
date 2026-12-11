"""Generative regressions. Docstrings identify the historical behaviors tested."""

import asyncio
import json
from collections.abc import AsyncGenerator
from copy import deepcopy
from typing import Annotated, Any, cast

import pytest
from hypothesis import example, given, settings, strategies as st
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator

from instructor.batch import BatchError, BatchJob, BatchProcessor
from instructor.cache import AutoCache, load_cached_response, make_request_cache_key, store_cached_response
from instructor.v2.core.errors import ConfigurationError, IncompleteOutputException, ResponseParsingError
from instructor.v2.core.json import (
    extract_json_from_codeblock,
    extract_json_from_stream,
    extract_json_from_stream_async,
)
from instructor.v2.core.messages import merge_consecutive_messages
from instructor.v2.core.mode import Mode
from instructor.v2.core.multimodal import Image, ImageWithCacheControl
from instructor.v2.core.providers import Provider
from instructor.v2.core.response_model import prepare_response_model
from instructor.v2.core.usage import _accumulate_models, _first_usage
from instructor.v2.dsl import partial
from instructor.v2.dsl.iterable import IterableModel, _ToolCallStart
from instructor.v2.dsl.json_tracker import JsonCompleteness
from instructor.v2.dsl.partial import Partial
from instructor.v2.providers.mistral.handlers import MistralMDJSONHandler
from instructor.v2.providers.openai.handlers import OpenAIMDJSONHandler
from instructor.v2.providers.openai.schema import make_strict_schema
from tests.coverage._streams import async_items as source, partition

text = st.text(max_size=32)
splits = st.lists(st.integers(0, 1000), max_size=20)


async def collect(gen: AsyncGenerator[Any, None]) -> list[Any]:
    return [item async for item in gen]


@given(text, splits)
def test_control_repair_is_partition_independent(value: str, cuts: list[int]) -> None:
    """723629d5. C1 and DEL are valid inside JSON strings."""
    document = json.dumps(value, ensure_ascii=False)
    noisy = "\x80" + "\x00".join(document) + "\x7f"
    sanitize = cast(Any, partial)._JsonControlCharSanitizer()
    assert "".join(map(sanitize, partition(noisy, cuts))) == document


class Item(BaseModel):
    value: str = Field(alias="wire")


items = cast(Any, IterableModel(Item))


@given(st.lists(text, max_size=5), splits)
def test_task_partition_preserves_items(values: list[str], cuts: list[int]) -> None:
    """694414e9, ec68a915, fb17c71e. Wrapper siblings must not escape as tasks."""
    data = {"tasks": [{"wire": v} for v in values], "other": {"wire": "extra"}}
    chunks = partition(json.dumps(data), cuts)
    expected = [Item(wire=v) for v in values]
    assert list(items.tasks_from_chunks(chunks)) == expected
    assert asyncio.run(collect(items.tasks_from_chunks_async(source(chunks)))) == expected


@given(text, splits)
def test_tool_calls_cannot_complete_each_other(value: str, cuts: list[int]) -> None:
    """2e393c11, ec68a915. A new tool call must close the old scanner."""
    chunks = partition(json.dumps({"wire": value})[:-1], cuts)
    with pytest.raises(IncompleteOutputException):
        list(items.tasks_from_chunks([*chunks, _ToolCallStart("}")]))


@given(text, text, splits)
def test_markdown_selection(first: str, last: str, cuts: list[int]) -> None:
    """c0ff0136, 2e393c11. Ignore injected objects preceding fenced output."""
    answer = json.dumps({"wire": last})
    document = json.dumps({"wire": first}) + "\n```json\n" + answer + "\n```"
    chunks = partition(document, cuts)
    assert extract_json_from_codeblock(document) == answer
    for single in (True, False):
        assert "".join(extract_json_from_stream(chunks, single_model=single)) == answer
        gen = extract_json_from_stream_async(source(chunks), single_model=single)
        assert "".join(asyncio.run(collect(gen))) == answer


class Snapshot(BaseModel):
    value: int | None = Field(alias="wire")

    @model_validator(mode="after")
    def record(self, info: ValidationInfo) -> "Snapshot":
        if info.context is not None:
            info.context["seen"].append(self.value)
        return self


snapshots = cast(Any, Partial[Snapshot])


@given(st.one_of(st.none(), st.integers(-1000, 1000)), splits)
def test_validate_complete_snapshot_once(value: int | None, cuts: list[int]) -> None:
    """536d7686, fcb74e59. Preserve aliases and nulls. Never validate an open root."""
    prefix = json.dumps({"": 0, "wire": value})[:-1]
    chunks = partition(prefix, cuts) + ["}"]
    for use_async in (False, True):
        seen: list[int | None] = []
        context = {"seen": seen}
        if use_async:
            result = asyncio.run(collect(snapshots.model_from_chunks_async(source(chunks), context=context)))
        else:
            result = list(snapshots.model_from_chunks(chunks, context=context))
        assert len(result) == len(chunks)
        assert seen == [value]
        assert result[-1] == Snapshot(wire=value)


@given(text, text)
@example("", "")
def test_root_completeness_is_independent_of_keys(key: str, value: str) -> None:
    tracker = JsonCompleteness()
    document = json.dumps({key: value, key + "x": 0})
    for candidate, expected in ((document, True), (document[:-1], False), ("", False)):
        tracker.analyze(candidate)
        tracker.get_complete_paths()
        assert tracker.document_complete is expected


class Repeated(BaseModel):
    primary: Item
    secondary: list[Item]
    labels: list[str] = Field(default_factory=list)


@given(text, text)
@settings(max_examples=30)
def test_sibling_reuse_is_local(a: str, b: str) -> None:
    """3f24d013, a3cc27de. Partial layers share one name and leave the original defaults intact."""
    first = cast(Any, Partial[Repeated])
    second = cast(Any, Partial[Repeated])
    primary = first.model_fields["primary"].annotation
    assert primary is first.model_fields["secondary"].annotation.__args__[0]
    assert primary is not second.model_fields["primary"].annotation
    assert Repeated.model_fields["labels"].default_factory is list
    optional = first.get_partial_model()
    assert optional.__name__ == first.__name__ == "PartialRepeated"
    assert optional.model_fields["labels"].default_factory is None
    value = {"primary": {"wire": a}, "secondary": [{"wire": b}]}
    assert list(first.model_from_chunks([json.dumps(value)])) == [Repeated.model_validate(value)]


class Pair(BaseModel):
    a: str = Field(validation_alias="b")
    b: str = Field(validation_alias="c")


@given(text, text)
def test_cache_restores_overlapping_aliases(a: str, b: str) -> None:
    """3d994be6, 3e994d07. Tagged and legacy field-name envelopes stay distinct."""
    pair = Pair.model_validate({"b": a, "c": b})
    cache = AutoCache()
    store_cached_response(cache, "key", pair)
    assert load_cached_response(cache, "key", Pair, strict=True) == pair
    cache.set("key", json.dumps({"model": pair.model_dump_json(), "raw": None}))
    assert load_cached_response(cache, "key", Pair, strict=True) == pair


@given(text, st.integers())
def test_cache_keys_separate_policy_and_system(prompt: str, number: int) -> None:
    """24752a62, 1c16044e. Non-string mapping keys cannot alias string keys."""

    def key(system: str, policy: Any) -> str | None:
        return make_request_cache_key(
            request={"system": system},
            args=(),
            response_model=Pair,
            provider="openai",
            mode="tools",
            namespace="tenant",
            context={"policy": policy},
            strict=True,
        )

    assert key(prompt, {number: True}) is None
    safe = key(prompt, {str(number): True})
    assert safe and safe != key(prompt + "!", {str(number): True})


@given(st.lists(text, min_size=1, max_size=12), text)
def test_message_runs_stop_at_tool_boundaries(run: list[str], tool_id: str) -> None:
    """4af8aa45, f6781717, e8239301. Preserve protocol metadata, order, and empty strings."""
    messages = [{"role": "assistant", "content": part} for part in run]
    boundary = {"role": "assistant", "content": "", "tool_call_id": tool_id}
    request = [*messages, boundary, *messages]
    original = deepcopy(request)
    merged = {"role": "assistant", "content": "\n\n".join(run)}
    assert merge_consecutive_messages(request) == [merged, boundary, merged]
    assert request == original


class Details(BaseModel):
    model_config = ConfigDict(extra="allow")
    count: int
    flag: bool


class Usage(BaseModel):
    details: Details | None = None


@given(st.lists(st.tuples(st.integers(0, 10000), st.booleans()), max_size=15))
def test_usage_sums_nested_numbers_but_preserves_flags(values: list[tuple[int, bool]]) -> None:
    """86af65d1, 450fd605, f69f6616, 545a0d3e. Each response owns its running totals."""
    total = Usage()
    running = 0
    for count, flag in values:
        response = Usage.model_validate({"details": {"count": count, "flag": flag, "extra": count}})
        _accumulate_models(response, total)
        running += count
        assert response.details is not total.details
        assert (
            response.model_dump()
            == total.model_dump()
            == {"details": {"count": running, "extra": running, "flag": flag}}
        )
        assert response.details is not None and response.details.flag is flag


@given(st.lists(text, unique=True, max_size=10))
def test_strict_schema_is_idempotent_and_private(names: list[str]) -> None:
    """93a913ec, a9767e23, 2549049b. Preserve recursive references and input schema."""
    node = {"type": "object", "properties": {name: {"$ref": "#/$defs/N"} for name in names}}
    schema = {"$defs": {"N": node}, "$ref": "#/$defs/N"}
    original = deepcopy(schema)
    strict = make_strict_schema(schema)
    assert strict["$defs"]["N"]["required"] == names
    assert strict["$defs"]["N"]["additionalProperties"] is False
    assert make_strict_schema(strict) == strict
    strict["$defs"]["N"]["properties"].clear()
    assert schema == original


class Cycle(BaseModel):
    child: "Cycle"


@given(st.integers(0, 12))
def test_required_recursive_placeholders_terminate(depth: int) -> None:
    """177f2d32. Neither class conversion nor placeholder construction may loop."""
    model = cast(Any, Partial[Cycle])
    model.get_partial_model().model_json_schema()
    snapshot = next(model.model_from_chunks(['{"child":' * depth + "{"]))
    for _ in range(depth):
        snapshot = snapshot.child
    assert snapshot.child is None


@given(st.lists(st.integers(-1000, 1000), min_size=1, max_size=8))
def test_partial_mapping_validates_finished_siblings(values: list[int]) -> None:
    """704d0de3. Open values stay raw while completed siblings are validated."""

    class Group(BaseModel):
        entries: dict[str, Snapshot]

    model = cast(Any, Partial[Group])
    doc = json.dumps({"entries": {str(i): {"wire": str(v)} for i, v in enumerate(values)}})
    first, last = model.model_from_chunks([doc[:-2], doc[-2:]])
    expected = [*values[:-1], str(values[-1])]
    assert [item.value for item in first.entries.values()] == expected
    assert [item.value for item in last.entries.values()] == values


@given(text, text)
def test_provider_json_prompts_do_not_mutate_input(system: str, user: str) -> None:
    request = {
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": user},
        ]
    }
    original = deepcopy(request)
    _, openai = OpenAIMDJSONHandler().prepare_request(Item, request)
    _, mistral = MistralMDJSONHandler().prepare_request(Item, request)
    assert openai == mistral
    instruction = openai["messages"][0]["content"][0]["text"]
    assert instruction.startswith(system + "\n\n")
    assert json.dumps(Item.model_json_schema(), indent=2, ensure_ascii=False) in instruction
    assert request == original


@given(text, st.integers(400, 599))
def test_batch_preserves_status_and_error(message: str, status: int) -> None:
    """1c27c6b8, 3ce4086c. Preserve the failing record and request identifier."""

    body = {"error": {"message": message}} if message else {}
    record = {"custom_id": "failed", "response": {"status_code": status, "body": body}}
    (result,) = BatchProcessor("openai/model", Item).parse_results(json.dumps(record))
    assert isinstance(result, BatchError)
    assert result.error_message == (message or f"HTTP {status} error")
    assert result.custom_id == "failed" and result.raw_data == record


@given(text)
def test_batch_truncation_precedes_validation(value: str) -> None:
    """7962b7ae. Even valid JSON is a failure if the provider reports truncation."""

    choice = {"finish_reason": "length", "message": {"content": json.dumps({"wire": value})}}
    record = {"custom_id": "short", "response": {"body": {"choices": [choice]}}}
    line = json.dumps(record)
    (result,) = BatchProcessor("openai/model", Item).parse_results(line)
    assert isinstance(result, BatchError)
    assert BatchJob.parse_from_string(line, Item) == ([], [record])


@given(st.text("abcxyz", min_size=1, max_size=12), text)
def test_parallel_dispatch_uses_unique_titles(title: str, value: str) -> None:
    """dd382f5f, 9bcef984. Use schema titles and reject missing tool calls."""
    from types import SimpleNamespace

    from instructor.v2.dsl.parallel import ParallelBase

    class Named(Item):
        model_config = ConfigDict(title=title)

    parser = ParallelBase(Item, Named)
    with pytest.raises(ValueError, match="unique tool names"):
        ParallelBase(Named, Named)
    function = SimpleNamespace(name=title, arguments=json.dumps({"wire": value}))
    message = SimpleNamespace(tool_calls=[SimpleNamespace(function=function)])
    response = SimpleNamespace(choices=[SimpleNamespace(message=message)])
    assert list(parser.from_response(response, Mode.PARALLEL_TOOLS)) == [Named(wire=value)]
    message.tool_calls = []
    with pytest.raises(ResponseParsingError):
        list(parser.from_response(response, Mode.PARALLEL_TOOLS))


@given(st.integers(1, 500), st.integers(0, 100), st.integers(0, 100))
@settings(max_examples=30)
def test_genai_overrides_are_request_local(tokens: int, default: int, override: int) -> None:
    """f539bf2b. Per-call sampling overrides must not modify generation_config."""
    pytest.importorskip("google.genai")
    from instructor.v2.core.mode import Mode
    from instructor.v2.core.providers import Provider
    from instructor.v2.core.registry import mode_registry

    config = {"max_tokens": tokens, "temperature": default / 100}
    request = {"generation_config": config, "messages": [{"role": "user", "content": "q"}]}
    original = deepcopy(request)
    for mode in (Mode.TOOLS, Mode.JSON):
        prepare = mode_registry.get_handlers(Provider.GENAI, mode).request_handler
        _, prepared = prepare(Item, {**request, "temperature": override / 100})
        assert prepared["config"].max_output_tokens == tokens
        assert prepared["config"].temperature == override / 100
        assert request == original


@given(text, text)
def test_bedrock_ignores_reasoning_and_preserves_choice(before: str, answer: str) -> None:
    """394fe2a3, aea93656, adbb5f5f, 87d36cc7. Select final JSON and own nested config."""
    from instructor.v2.providers.bedrock.handlers import (
        BedrockMDJSONHandler,
        BedrockToolsHandler,
        BedrockToolsStrictHandler,
    )

    request = {"messages": [{"role": "user", "content": before}], "toolConfig": {"toolChoice": {"auto": {}}}}
    original = deepcopy(request)
    for handler in (BedrockToolsHandler(), BedrockToolsStrictHandler()):
        _, prepared = handler.prepare_request(Item, request)
        assert prepared["toolConfig"]["toolChoice"] == {"auto": {}}
        assert prepared["toolConfig"] is not request["toolConfig"]
        assert request == original
    blocks = [
        {"reasoningContent": {"reasoningText": {"text": before}}},
        {"text": json.dumps({"wire": before}) + "\n" + json.dumps({"wire": answer})},
    ]
    result = BedrockMDJSONHandler().parse_response({"output": {"message": {"content": blocks}}}, Item)
    assert isinstance(result, Item) and result.value == answer


@given(st.sampled_from(["minimum", "maximum", "multipleOf", "minLength", "maxLength", "minItems"]), st.integers(2, 100))
def test_bedrock_distinguishes_constraints_from_keys(keyword: str, bound: int) -> None:
    """ea7e9cde, 80f744be, 94850802. Keywords are constraints only in schema position."""
    from instructor.v2.providers.bedrock.handlers import _prepare_bedrock_strict_schema

    class Allowed(BaseModel):
        value: str = Field(alias=keyword)

    class Forbidden(BaseModel):
        value: list[int] = Field(json_schema_extra={keyword: bound})

    assert keyword in _prepare_bedrock_strict_schema(Allowed)["properties"]
    with pytest.raises(ConfigurationError, match=keyword):
        _prepare_bedrock_strict_schema(Forbidden)


@given(st.integers(0, 1024), st.integers(0, 1024))
@settings(max_examples=30)
def test_genai_thinking_budget_uses_explicit_override(default: int, override: int) -> None:
    """5ac647fc, 125ae734, 00493462. Top-level thinking settings take precedence."""
    types = pytest.importorskip("google.genai.types")
    from instructor.v2.providers.gemini.utils import update_genai_kwargs

    config = types.GenerateContentConfig(thinking_config=types.ThinkingConfig(thinking_budget=default))
    selected = types.ThinkingConfig(thinking_budget=override)
    assert update_genai_kwargs({"config": config}, {})["thinking_config"].thinking_budget == default
    assert update_genai_kwargs({"config": config, "thinking_config": selected}, {})["thinking_config"] == selected
    assert config.thinking_config.thinking_budget == default


@given(text, st.one_of(st.none(), st.integers(-1000, 1000)))
@settings(max_examples=30)
def test_typed_dict_optional_readonly_fields(value: str, count: int | None) -> None:
    """08bfc2b6, f530ca0f, dcf9b4fc. Preserve omitted keys in iterable TypedDict schemas."""
    from typing_extensions import NotRequired, ReadOnly, TypedDict

    class Record(TypedDict):
        value: str
        count: NotRequired[ReadOnly[int]]

    wrapper = cast(Any, prepare_response_model(list[Record]))
    record: dict[str, Any] = {"value": value}
    if count is not None:
        record["count"] = count
    item = wrapper.task_type.model_validate(record)
    assert item["value"] == item.value == value
    assert ("count" in item) == ("count" in record)
    for key in record:
        assert item[key] == record[key]
    assert item.model_dump(exclude_unset=True) == record
    assert wrapper.task_type.model_json_schema()["required"] == ["value"]


@given(st.integers())
def test_typed_dict_plans_follow_edited_annotations(value: int):
    from typing_extensions import TypedDict

    class Row(TypedDict):
        count: int

    numeric = cast(Any, prepare_response_model(Row))
    assert prepare_response_model(Row) is numeric
    assert numeric.model_validate({"count": value}).count == value
    Row.__annotations__["count"] = str
    textual = cast(Any, prepare_response_model(Row))
    assert textual is not numeric
    assert textual.model_validate({"count": str(value)}).count == str(value)


def test_nested_field_metadata_and_rebuilt_models_are_not_stale():
    from typing_extensions import TypedDict

    class Item(BaseModel):
        value: int

    class Row(TypedDict):
        values: list[Item]

    class ItemCopy(BaseModel):
        name: str

    hints: list[Any] = [Row, list[Item | ItemCopy], dict[str, Item]]
    originals = [prepare_response_model(hint) for hint in hints]
    assert originals == [prepare_response_model(hint) for hint in hints]
    Item.model_rebuild(force=True)
    assert all(prepare_response_model(hint) is not original for hint, original in zip(hints, originals, strict=True))

    field = Field(description="Before")
    Row.__annotations__["values"] = list[Annotated[int, field]]
    before = cast(Any, prepare_response_model(Row))
    field.description = "After"
    after = cast(Any, prepare_response_model(Row))
    assert after is not before
    assert after.model_json_schema()["properties"]["values"]["items"]["description"] == "After"


counts = st.integers(0, 2**63 - 1)


@given(
    counts,
    counts,
    st.none() | st.fixed_dictionaries({}, optional={"audio_tokens": counts, "cached_tokens": counts}),
    st.none()
    | st.fixed_dictionaries(
        {}, optional={"audio_tokens": counts, "reasoning_tokens": counts, "accepted_prediction_tokens": counts}
    ),
)
def test_first_chat_usage_matches_addition_to_zero(
    incoming: int, outgoing: int, prompt: dict[str, int] | None, completion: dict[str, int] | None
) -> None:
    """f736fc17. Seeding a total must preserve both token detail blocks and isolate copies."""
    from openai.types import CompletionUsage

    from instructor.v2.core.retry import _initialize_usage

    raw = CompletionUsage.model_validate(
        {
            "prompt_tokens": incoming,
            "completion_tokens": outgoing,
            "total_tokens": incoming + outgoing,
            "prompt_tokens_details": prompt,
            "completion_tokens_details": completion,
        }
    )
    expected = _initialize_usage(Provider.OPENAI)
    assert expected.prompt_tokens_details.cached_tokens == expected.prompt_tokens_details.audio_tokens == 0
    old_prompt, old_completion = (raw.prompt_tokens_details, raw.completion_tokens_details)
    reference = raw.model_copy(deep=True)
    _accumulate_models(reference, expected)
    actual = _first_usage(raw)
    assert isinstance(actual, CompletionUsage)
    assert actual.model_dump() == expected.model_dump() == raw.model_dump() == reference.model_dump()
    assert actual.model_dump(exclude_unset=True) == expected.model_dump(exclude_unset=True)
    assert raw.model_dump(exclude_unset=True) == reference.model_dump(exclude_unset=True)
    if old_prompt is not None:
        assert raw.prompt_tokens_details is old_prompt
    if old_completion is not None:
        assert raw.completion_tokens_details is old_completion
    assert actual.prompt_tokens_details is not raw.prompt_tokens_details
    assert actual.completion_tokens_details is not raw.completion_tokens_details


finite = st.floats(allow_nan=False, allow_infinity=False)


@example(5.405999249480544, 9.230824398201769, 0.3912960502346249)
@example(6.958328667684435, 6.958328667684436, 0.029592284495251062)
@given(finite, finite, st.floats(0, 1))
def test_decision_scores_stay_inside_finite_declared_bounds(a, b, ratio):
    from math import nextafter

    from instructor.decisions import Score
    from instructor.decisions.schema import build_questions, parse_answers

    if a == b:
        return
    low, high = sorted([a, b])
    score = Score("Quality", ["bad", "good"], scale=(low, high))

    class Rating(BaseModel):
        quality: Annotated[float, score]

    fields = build_questions(Rating, {})

    def at(t: float) -> float:
        answers = {"answers": {"quality": {"type": "score", "score": t}}}
        return parse_answers(Rating, fields, answers, {}, True).quality

    assert at(0.0) == low <= at(ratio) <= at(nextafter(ratio, 1.0)) <= high == at(1.0)


@given(
    marker=st.sampled_from([b"GIF87a", b"GIF89a", b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"RIFF1234WEBP"]),
    payload=st.binary(max_size=128),
)
def test_binary_images_have_the_same_payload_as_inline_images(marker: bytes, payload: bytes) -> None:
    """The bytes path must preserve every byte, including non-UTF-8 image data."""
    import base64

    raw = marker + payload
    image = Image.autodetect(raw)
    encoded = base64.b64encode(raw).decode("ascii")
    uri = f"DATA:{image.media_type.upper()};BASE64,{encoded}"
    inline = ImageWithCacheControl.from_base64(uri)
    assert inline.data == image.data == encoded
    assert inline.to_openai(Mode.TOOLS) == image.to_openai(Mode.TOOLS)


@given(st.integers())
def test_incomplete_json_fence_is_not_accepted(number: int) -> None:
    from instructor.v2.core.function_calls import _validate_model_from_json

    with pytest.raises(json.JSONDecodeError):
        _validate_model_from_json(int, f"```json\n{number}")


def test_wrapper_tail_is_never_interpreted_as_a_task() -> None:
    class Row(BaseModel):
        value: int

    blocks = ['{"tasks":[{"value":1}],"metadata":', r'\[{"value":2}]}']
    assert list(IterableModel(Row).tasks_from_chunks(blocks)) == [Row(value=1)]


@given(counts, counts, counts | st.none(), counts | st.none())
def test_first_anthropic_usage_matches_addition_to_zero(in_tokens, out_tokens, cached, created):
    """5fb0dce2, 0cc3694e. Retain SDK field presence and isolate both usage objects."""
    from anthropic.types import Usage

    from instructor.v2.providers.anthropic.usage import initialize_usage, update_total_usage

    record = Usage(
        input_tokens=in_tokens,
        output_tokens=out_tokens,
        cache_read_input_tokens=cached,
        cache_creation_input_tokens=created,
    )
    reference = record.model_copy(deep=True)
    expected = initialize_usage()
    assert update_total_usage(reference, expected)
    total = _first_usage(record, True)
    assert isinstance(total, Usage)
    assert total == expected == reference == record
    assert total.model_fields_set == expected.model_fields_set
    assert reference.model_fields_set == record.model_fields_set
    record.input_tokens += 1
    assert total.input_tokens == in_tokens
