from __future__ import annotations

import inspect
import sys
from collections.abc import Iterable
from copy import deepcopy
from types import SimpleNamespace
from typing import Any, Union, cast

import anthropic
import pytest
from anthropic.types import TextBlock, ThinkingBlock
from hypothesis import given, settings, strategies as st
from pydantic import BaseModel, PrivateAttr, ValidationError

from instructor.v2.core.errors import (
    ConfigurationError,
    IncompleteOutputException,
    ResponseParsingError,
    ValidationError as InstructorValidationError,
)
from instructor.v2.core.mode import Mode
from instructor.v2.core.multimodal import PDF, Audio, Image
from instructor.v2.core.patch import patch_v2
from instructor.v2.core.providers import Provider
from instructor.v2.dsl.iterable import IterableModel
from instructor.v2.dsl.parallel import ParallelBase
from instructor.v2.dsl.partial import Partial
from instructor.v2.providers.anthropic import handlers
from instructor.v2.providers.anthropic.handlers import (
    AnthropicJSONHandler,
    AnthropicParallelToolsHandler,
    AnthropicStructuredOutputsHandler,
    AnthropicToolsHandler,
    SystemMessage,
    combine_system_messages,
    extract_system_messages,
    process_messages_for_anthropic,
    serialize_message_content,
)
from tests.coverage._anthropic import message, tool
from tests.coverage._openai import chat_completion
from tests.coverage._streams import async_items, collect_chunks, collect_items, resolve


class User(BaseModel):
    name: str
    _raw_response: Any = PrivateAttr(default=None)


class Job(BaseModel):
    title: str


_HANDLERS = (
    AnthropicToolsHandler,
    AnthropicParallelToolsHandler,
    AnthropicJSONHandler,
    AnthropicStructuredOutputsHandler,
)
_PARALLEL = cast(Any, Iterable[Union[User, Job]])


def block(value: str) -> SystemMessage:
    return {"type": "text", "text": value}


def chunk(**delta: Any) -> SimpleNamespace:
    return SimpleNamespace(delta=SimpleNamespace(**delta))


def test_system_messages_combine_all_supported_shapes_and_reject_invalid() -> None:
    first, second = block("first"), block("second")
    assert combine_system_messages(None, "first") == "first"
    assert combine_system_messages("first", "second") == "first\n\nsecond"
    assert combine_system_messages([first], [second]) == [first, second]
    assert combine_system_messages("first", [second]) == combine_system_messages([first], "second") == [first, second]
    for existing, new in [(1, "valid"), (None, 1)]:
        with pytest.raises(ValueError, match="System messages must be strings or lists"):
            combine_system_messages(cast(Any, existing), cast(Any, new))


def test_system_blocks_skip_empty_and_unrelated_turns():
    assert extract_system_messages([]) == []
    turns = [dict(role="user", content="hi")]
    systems = [dict(role="system", content=text) for text in (None, "a", [None, block("b"), "c"])]
    assert extract_system_messages([*turns, *systems]) == list(map(block, "abc"))
    with pytest.raises(ValueError, match="Unsupported content type"):
        extract_system_messages([dict(role="system", content=4)])


def test_serialization_keeps_native_blocks_and_encodes_local_media():
    image = Image(source="image", media_type="image/png", data="aW1hZ2U=")
    pdf = PDF(source="pdf", data="cGRm")
    audio = Audio(source="audio", media_type="audio/wav", data="YXVkaW8=")
    url = "hTTps://example.test/sample.wav"
    remote = Audio(source=url, media_type="audio/wav")
    native = block("original")
    user = User(name="Ada")
    result = serialize_message_content([image, pdf, audio, remote, "hello", native, {"user": user}, 3])
    for encoded, kind, media in zip(result[:3], ("image", "document", "audio"), (image, pdf, audio), strict=True):
        assert encoded == dict(type=kind, source=dict(type="base64", media_type=media.media_type, data=media.data))
    assert result[3] == dict(type="audio", source=dict(type="url", url=url))
    assert result[4:] == [block("hello"), native, {"user": {"name": "Ada"}}, 3] and result[5] is native

    plain = [dict(role="user", content="plain"), dict(role="assistant")]
    first = dict(role="user", content=["hello", user])
    assert process_messages_for_anthropic([first, dict(role="assistant", content=user), *plain]) == [
        dict(role="user", content=[block("hello"), {"name": "Ada"}]),
        dict(role="assistant", content={"name": "Ada"}),
        *plain,
    ]
    assert first["content"] == ["hello", user]


def test_output_detection_tracks_the_installed_signature(monkeypatch):
    from anthropic.resources.messages import Messages

    monkeypatch.setattr(Messages, "create", lambda _self, *, output_config=None: output_config)
    assert handlers._anthropic_supports_output_config() and not handlers._anthropic_supports_output_format()
    monkeypatch.setattr(Messages, "create", lambda _self, *, output_format=None: output_format)
    assert handlers._anthropic_supports_output_format() and not handlers._anthropic_supports_output_config()
    with monkeypatch.context() as unavailable:
        unavailable.setattr(Messages, "create", object())
        assert not handlers._anthropic_supports_output_format()
    monkeypatch.setitem(sys.modules, "anthropic.resources.messages", None)
    assert not handlers._anthropic_supports_output_format()


@pytest.mark.parametrize("kind", _HANDLERS)
@given(parts=st.lists(st.text(min_size=1, max_size=12), max_size=7))
@settings(max_examples=12)
async def test_anthropic_streams_ignore_metadata_and_report_a_terminal_limit(kind, parts, asynchronous):
    """faa7fbb1, 2a04f1b6. Check limits even between complete items."""
    limit = chunk(stop_reason="max_tokens")
    events = [object(), chunk(text=""), *(chunk(text=p, partial_json=p) for p in parts)]
    handler = kind()
    assert await collect_chunks(handler, events, asynchronous) == parts
    with pytest.raises(IncompleteOutputException) as e:
        await collect_chunks(handler, [*events, limit, object()], asynchronous, require_complete=True)
    assert e.value.last_completion is limit
    handler.mode = Mode.MD_JSON
    assert not await collect_chunks(handler, [chunk(text="ignore")], asynchronous)


def test_message_converter_selects_the_anthropic_dialect(monkeypatch):
    def echo(messages, mode, autodetect_images):
        return [dict(turns=messages, mode=mode, detect=autodetect_images)]

    monkeypatch.setattr(handlers, "convert_messages_v1", echo)
    turns = [dict(role="user", content="hello")]
    assert AnthropicJSONHandler().convert_messages(turns) == echo(turns, Mode.ANTHROPIC_JSON, False)
    assert AnthropicToolsHandler().convert_messages(turns, True) == echo(turns, Mode.ANTHROPIC_TOOLS, True)


async def test_legacy_stream_marker_is_consumed_once(asynchronous):
    tools = AnthropicToolsHandler()
    iterable = IterableModel(User)
    tools.mark_streaming_model(iterable, True)
    events = [chunk(partial_json='{"tasks":[{"name":"Ada"},{"name":"Grace"}]}')]
    source = async_items(events) if asynchronous else events
    values = tools.parse_response(source, iterable, validation_context={"request": "one"}, strict=asynchronous)
    assert inspect.isasyncgen(values) if asynchronous else inspect.isgenerator(values)
    assert await collect_items(values, asynchronous) == [User(name="Ada"), User(name="Grace")]
    for candidate in (iterable, None, ParallelBase(User)):
        assert tools._consume_streaming_flag(candidate) is False

    handler = AnthropicJSONHandler()
    model = Partial[User]
    handler._register_streaming_from_kwargs(model, {"stream": True})
    events = [chunk(text='{"name":"Ad'), chunk(text='a"}')]
    source = async_items(events) if asynchronous else events
    items = handler.parse_response(source, model)
    assert [x.name for x in await collect_items(items, asynchronous)] == ["Ad", "Ada"]
    handler.mark_streaming_model(User, True)
    handler.mark_streaming_model(model, False)
    handler._register_streaming_from_kwargs(None, {"stream": True})
    assert handler._consume_streaming_flag(User) is False


def test_extension_receives_an_anthropic_stream_extractor() -> None:
    class StreamingProtocol(BaseModel):
        @classmethod
        def from_streaming_response(cls, response: Any, **kwargs: Any) -> Iterable[str]:
            assert response == ["chunk"]
            assert callable(kwargs["stream_extractor"])
            return iter(["one", "two"])

    handler = AnthropicJSONHandler()
    assert handler._parse_streaming_response(StreamingProtocol, ["chunk"], None, None) == ["one", "two"]


@pytest.mark.parametrize("kind", [AnthropicToolsHandler, AnthropicJSONHandler, AnthropicStructuredOutputsHandler])
def test_all_modes_hoist_system_and_serialize_model_blocks_without_mutation(kind, monkeypatch):
    monkeypatch.setattr(handlers, "_anthropic_supports_output_config", lambda: True)
    handler = kind()
    source = dict(
        system="existing",
        messages=[dict(role="system", content="extract"), dict(role="user", content=["hello", User(name="input")])],
    )
    before = deepcopy(source)
    model, row = handler.prepare_request(User, source)
    assert source == before and issubclass(model, User)
    assert model.model_fields.keys() == User.model_fields.keys()
    assert row["system"][:2] == [block("existing"), block("extract")]
    assert row["messages"] == [dict(role="user", content=[block("hello"), {"name": "input"}])]
    if kind is AnthropicToolsHandler:
        assert row["tools"][0]["name"] == "User"
        assert row["tool_choice"] == dict(type="tool", name="User", disable_parallel_tool_use=True)
    if kind is AnthropicJSONHandler:
        assert "json_schema" in row["system"][-1]["text"] and '"name"' in row["system"][-1]["text"]
    if kind is AnthropicStructuredOutputsHandler:
        assert row["output_config"]["format"]["type"] == "json_schema"


def test_raw_requests_primitives_and_explicit_tool_choice():
    options = dict(messages=[], tool_choice={"type": "any"})
    for h in (AnthropicJSONHandler(), AnthropicToolsHandler(), AnthropicParallelToolsHandler()):
        assert h.prepare_request(None, options) == (None, options)
    model, row = AnthropicToolsHandler().prepare_request(cast(Any, str), options)
    assert model and model.__name__ == row["tools"][0]["name"] == "Response"
    assert row["tool_choice"] == options["tool_choice"]
    _, row = AnthropicToolsHandler().prepare_request(User, dict(thinking=dict(type="enabled", budget_tokens=1024)))
    assert row["tool_choice"] == {"type": "auto"}
    assert row["system"] == [block("Return only the tool call and no additional text.")]


@pytest.mark.parametrize(
    ("model", "thinking", "choice"),
    [
        ("claude-sonnet-4-6", {"type": "adaptive"}, "auto"),
        ("claude-opus-5-5", None, "auto"),
        ("anthropic.claude-sonnet-5-5-20261001-v1:0", None, "auto"),
        ("claude-fable-5.1", None, "auto"),
        ("claude-mythos-5-1", None, "auto"),
        ("claude-fable-5-2", None, "auto"),
        ("claude-mythos-5.2", None, "auto"),
        ("claude-opus-5", None, "tool"),
        ("claude-haiku-5-5", None, "tool"),
        ("claude-opus-5-50", None, "tool"),
    ],
)
@given(namespace=st.sampled_from(["", "eu.", "models/", "arn:"]))
def test_tool_choice_for_thinking_and_model_versions(model, thinking, choice, namespace) -> None:
    from instructor.batch import BatchRequest

    model = namespace + model
    if thinking is None:
        batch = BatchRequest(custom_id="local", messages=[], model=model, response_model=User)
        params = batch.to_anthropic_format()["params"]
        assert params["tool_choice"]["type"] == choice
        assert ("temperature" in params) == (choice == "tool" and "haiku" not in model)
        if choice == "tool":
            assert params["tool_choice"]["name"] == params["tools"][0]["name"]
    kwargs: dict[str, Any] = {"model": model, "messages": [], "system": "Keep this instruction."}
    if thinking:
        kwargs["thinking"] = thinking
    handler = AnthropicToolsHandler()
    _, request = handler.prepare_request(User, kwargs)
    assert request["tool_choice"]["type"] == choice
    if choice == "auto":
        assert "Keep this instruction." in str(request["system"])
        assert "Return only the tool call" in str(request["system"])
    else:
        assert request["tool_choice"]["name"] == "User"
    _, explicit = handler.prepare_request(User, {**kwargs, "tool_choice": {"type": "none"}})
    assert explicit["tool_choice"] == {"type": "none"}


def test_tools_reask_handles_text_only_and_old_sdk_blocks() -> None:
    handler = AnthropicToolsHandler()
    exception = ValueError("name is required")

    text_only = handler.handle_reask({"messages": []}, message(TextBlock(type="text", text="not a tool")), exception)
    assert text_only["messages"][0]["role"] == "assistant"
    assert text_only["messages"][1]["content"].startswith("Validation Error due to no tool invocation")

    payload = dict(type="tool_use", id="old", name="User", input={})
    older = SimpleNamespace(type="tool_use", id="old", model_dump=lambda: payload)
    assistant, user = handler.handle_reask({}, cast(Any, SimpleNamespace(content=[older])), exception)["messages"]
    assert assistant["content"] == [payload]
    (result,) = user["content"]
    assert result["tool_use_id"] == "old" and result["is_error"] and str(exception) in result["content"]


@pytest.mark.parametrize("handler", [AnthropicToolsHandler(), AnthropicParallelToolsHandler()])
def test_both_parallel_entry_points_apply_tool_selection(handler):
    source = dict(
        system="existing", messages=[dict(role="system", content="extract"), dict(role="user", content="find both")]
    )
    model, req = handler.prepare_request(_PARALLEL, source)
    assert model is _PARALLEL
    assert req["system"] == [block("existing"), block("extract")]
    assert req["messages"] == [dict(role="user", content="find both")]
    assert {s["name"] for s in req["tools"]} == {"User", "Job"}
    assert req["tool_choice"] == {"type": "auto"}
    for reply in (None, object()):
        assert list(handler.parse_response(reply, model)) == []
    with pytest.raises(ConfigurationError, match="stream=True"):
        AnthropicParallelToolsHandler().prepare_request(_PARALLEL, dict(stream=True))


@pytest.mark.parametrize("handler", [AnthropicToolsHandler(), AnthropicParallelToolsHandler()])
@given(names=st.lists(st.sampled_from(["User", "Job"]), max_size=6), position=st.integers(0, 6))
def test_unknown_tool_fails_and_reask_acknowledges_every_call(handler, names, position):
    """b113c931, #2485. A retry must include a result for every tool ID, in order."""
    names = [*names[:position], "Unknown", *names[position:]]
    ids = [f"toolu_{i}" for i in range(len(names))]
    args = {"Job": {"title": "Engineer"}, "User": {"name": "Ada"}, "Unknown": {}}
    calls = [tool(name, args[name], ref) for name, ref in zip(names, ids, strict=True)]
    reply = message(TextBlock(type="text", text="calls"), *calls, stop_reason="tool_use")
    with pytest.raises(ResponseParsingError, match="Unknown"):
        list(handler.parse_response(reply, _PARALLEL, strict=True))
    error = InstructorValidationError("wrong job") if position % 2 else ValueError("wrong job")
    rows = handler.handle_reask({"messages": []}, reply, error)["messages"]
    assert [m["role"] for m in rows] == ["assistant", "user"]
    assert [r["tool_use_id"] for r in rows[1]["content"]] == ids
    assert all(r["is_error"] is True and "wrong job" in r["content"] for r in rows[1]["content"])


@given(st.text(max_size=30), st.booleans())
def test_single_model_keeps_raw_response_and_validates_last_text(name, strict):
    """f782b80d, af04d306, 1f7926d5, c7746f4e. Skip thinking and keep citation metadata on the raw reply."""
    value = User(name=name)
    wire = value.model_dump_json()
    preamble = TextBlock(type="text", text="analysis")
    for handler, part in (
        (AnthropicToolsHandler(), tool("User", {"name": name})),
        (AnthropicJSONHandler(), TextBlock(type="text", text=f"result: ```json\n{wire}\n```")),
        (AnthropicStructuredOutputsHandler(), TextBlock(type="text", text=wire)),
    ):
        reply = message(ThinkingBlock(type="thinking", thinking="private", signature="sig"), preamble, part)
        parsed = handler.parse_response(reply, User, validation_context={"source": "test"}, strict=strict)
        assert parsed == value and parsed._raw_response is reply
        assert not hasattr(parsed, "citations")
        assert (reply.usage.input_tokens, reply.usage.output_tokens) == (11, 7)
        if isinstance(part, TextBlock):
            turns = handler.handle_reask({"messages": []}, reply, ValueError("bad name"))["messages"]
            assert "Recall the function correctly" in turns[-1]["content"]
            assert "bad name" in turns[-1]["content"] and turns[-1]["content"].endswith(part.text)


@pytest.mark.parametrize("handler", [AnthropicJSONHandler(), AnthropicStructuredOutputsHandler()])
def test_textless_reply_and_unexpected_shape_produce_usable_feedback(handler):
    for response, reason in [
        (object(), "must be an Anthropic Message"),
        (message(tool("User", {})), "No text content"),
    ]:
        with pytest.raises(ResponseParsingError, match=reason) as error:
            handler.parse_response(response, User)
        assert error.value.raw_response is response
        hint = handler.handle_reask({"messages": []}, response, error.value)["messages"][-1]["content"]
        assert hint.endswith("No text content found in response")


def test_limits_are_terminal_in_every_mode():
    reply = message(
        tool("User", {"name": "Ada"}), TextBlock(type="text", text='{"name":"Ada"}'), stop_reason="max_tokens"
    )
    for kind in _HANDLERS:
        model = _PARALLEL if kind is AnthropicParallelToolsHandler else User
        with pytest.raises(IncompleteOutputException) as e:
            kind().parse_response(reply, model)
        assert e.value.last_completion is reply


@given(name=st.text(max_size=20), count=st.sampled_from([None, 0, 2, 3]))
@settings(max_examples=16)
async def test_missing_or_duplicate_tool_calls_retry_once_with_valid_history(name, count, asynchronous):
    """No tool is a validation error, even if an SDK supplies null content."""
    invalid = (
        SimpleNamespace(content=None) if count is None else message(*(tool("User", {}, str(i)) for i in range(count)))
    )
    first, last = {"role": "user", "content": "extract"}, message(tool("User", {"name": name}))
    with pytest.raises(ValidationError) as error:
        AnthropicToolsHandler().parse_response(invalid, User)
    assert error.value.errors()[0]["type"] == ("too_long" if count else "too_short")

    rows = []

    def call(**request):
        rows.append(request["messages"])
        return invalid if len(rows) == 1 else last

    async def acall(**request):
        return call(**request)

    run = patch_v2(acall if asynchronous else call, Provider.ANTHROPIC, Mode.TOOLS)
    parsed = await resolve(run(messages=[first], response_model=User, max_retries=2), asynchronous)
    assert parsed.name == name and parsed._raw_response is last
    initial, corrected = rows
    assert initial == [first] and corrected[0] == first
    assert all(m["content"] for m in corrected) and corrected[-1]["role"] == "user"
    if count:
        assert [b["tool_use_id"] for b in corrected[-1]["content"]] == [str(i) for i in range(count)]
    else:
        assert "Recall the function correctly" in corrected[-1]["content"]


def test_legacy_chat_shaped_json_replies():
    handler = AnthropicJSONHandler()
    reply = chat_completion(content='{"name":"Grace"}')
    assert handler.parse_response(reply, User, strict=True).name == "Grace"
    exhausted = chat_completion(content="{", finish_reason="length")
    with pytest.raises(IncompleteOutputException) as exc:
        handler.parse_response(exhausted, User)
    assert exc.value.last_completion is exhausted.choices[0]
    with pytest.raises(ResponseParsingError, match="No choices"):
        handler.parse_response(SimpleNamespace(choices=[]), User)


@pytest.fixture
def beta(monkeypatch):
    monkeypatch.setattr(handlers, "_anthropic_supports_output_format", lambda: True)
    monkeypatch.setattr(handlers, "_anthropic_supports_output_config", lambda: False)
    return AnthropicStructuredOutputsHandler()


def test_unsupported_sdk_falls_back_to_prompt(beta, monkeypatch):
    with pytest.raises(ConfigurationError, match="requires a `response_model`"):
        beta.prepare_request(None, {})
    monkeypatch.setattr(handlers, "_anthropic_supports_output_format", lambda: False)
    with pytest.warns(UserWarning, match="falling back to JSON mode instructions"):
        model, row = beta.prepare_request(User, {})
    assert model is User and "json_schema" in row["system"][0]["text"]
    assert not {"output_format", "output_config"}.intersection(row)
    reply = message(TextBlock(type="text", text=' ```json\n{"name":"Ada"}\n```'))
    assert beta.parse_response(reply, User, strict=True) == User(name="Ada")


_BETA = "structured-outputs-2025-11-13"


@pytest.mark.parametrize("tags", [None, "other", ("other",), [_BETA]])
def test_beta_format_preserves_tags_and_replaces_tools(beta, tags, monkeypatch):
    schema = dict(title="User", type="object", additionalProperties=False)
    monkeypatch.setattr(anthropic, "transform_schema", lambda _model: schema, raising=False)
    options = dict(system="existing", tools=[{"name": "legacy"}], tool_choice={"type": "auto"}, betas=tags)
    options["messages"] = [dict(role="system", content="extract"), dict(role="user", content=User(name="a"))]
    original = deepcopy(options)
    model, row = beta.prepare_request(User, options)
    assert model is User and options == original
    assert row["system"] == [block("existing"), block("extract")]
    assert row["messages"] == [dict(role="user", content={"name": "a"})]
    assert row["output_format"] == dict(type="json_schema", schema=schema)
    assert row["betas"] == (["other", _BETA] if tags in ("other", ("other",)) else [_BETA])
    assert not {"tools", "tool_choice"}.intersection(row)


def test_beta_uses_pydantic_without_transform(beta, monkeypatch):
    monkeypatch.delattr(anthropic, "transform_schema", raising=False)
    with pytest.warns(UserWarning, match="Falling back to response_model.model_json_schema"):
        model, row = beta.prepare_request(User, {})
    assert model is User and row["betas"] == [_BETA]
    assert row["output_format"]["schema"] == User.model_json_schema()
