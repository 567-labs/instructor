"""Offline coverage for the VertexAI v2 client, handlers, and helpers."""

from __future__ import annotations

import importlib
import json
import sys
from collections.abc import Iterable
from types import SimpleNamespace
from typing import Any, Union, cast
from unittest.mock import Mock

import pytest
import vertexai.generative_models as gm
from hypothesis import given, settings, strategies as st
from pydantic import BaseModel

from instructor import Mode
from instructor.v2.core.client import AsyncInstructor, Instructor
from instructor.v2.core.errors import ClientError, ConfigurationError, ModeError, ResponseParsingError
from instructor.v2.core.providers import Provider
from instructor.v2.core.templating import apply_template, handle_templating
from instructor.v2.dsl.iterable import IterableModel
from instructor.v2.dsl.partial import Partial
from instructor.v2.dsl.simple_type import ModelAdapter
from instructor.v2.providers.vertexai import handlers, templating
from instructor.v2.providers.vertexai.parallel import VertexAIParallelBase, VertexAIParallelModel
from tests.coverage._streams import async_items, collect_chunks, collect_items

vertex_client = importlib.import_module("instructor.v2.providers.vertexai.client")


class Weather(BaseModel):
    """Weather requested for a city."""

    city: str


class Score(BaseModel):
    """A numeric score."""

    value: int


def _part(*, name: str = "Weather", args: dict[str, Any] | None = None, text: str | None = None) -> SimpleNamespace:
    return SimpleNamespace(function_call=SimpleNamespace(name=name, args=args or {}), text=text)


def _response(*parts: Any, text: str = "") -> SimpleNamespace:
    return SimpleNamespace(text=text, candidates=[SimpleNamespace(content=SimpleNamespace(parts=list(parts)))])


def test_vertexai_lazy_exports_resolve_and_unknown_exports_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    package = importlib.import_module("instructor.v2.providers.vertexai")

    for name in package.__all__:
        monkeypatch.delitem(package.__dict__, name, raising=False)
        resolved = getattr(package, name)
        module_path, attr_name = package._LAZY_ATTRS[name]
        expected = getattr(importlib.import_module(module_path, package.__name__), attr_name)
        assert resolved is expected
        assert package.__dict__[name] is expected

    with pytest.raises(AttributeError, match="not_exported"):
        package.__getattr__("not_exported")


def test_vertexai_client_validates_mode_and_client_type() -> None:
    model = object.__new__(gm.GenerativeModel)

    with pytest.raises(ModeError) as unsupported:
        vertex_client.from_vertexai(model, mode=Mode.JSON)
    assert unsupported.value.mode == Mode.JSON.value
    assert unsupported.value.provider == Provider.VERTEXAI.value
    assert Mode.TOOLS.value in unsupported.value.valid_modes

    with pytest.raises(ClientError, match="Got: object"):
        vertex_client.from_vertexai(cast(gm.GenerativeModel, object()), mode=Mode.TOOLS)


TOOLS = handlers.VertexAIToolsHandler()
JSON = handlers.VertexAIJSONHandler()
PARALLEL = handlers.VertexAIParallelToolsHandler()


def test_sdk_method_is_bound_to_the_matching_client(monkeypatch, asynchronous):
    model = object.__new__(gm.GenerativeModel)
    patch = Mock(side_effect=lambda func, **_: func)
    monkeypatch.setattr(vertex_client, "patch_v2", patch)
    mode = Mode.MD_JSON if asynchronous else Mode.TOOLS
    client = vertex_client.from_vertexai(model, mode=mode, use_async=asynchronous)
    assert type(client) is (AsyncInstructor if asynchronous else Instructor)
    assert client.client is model and client.mode is mode and client.provider is Provider.VERTEXAI
    method = model.generate_content_async if asynchronous else model.generate_content
    patch.assert_called_once_with(func=method, mode=mode, provider=Provider.VERTEXAI)


def test_missing_sdk_and_missing_sdk_attributes_explain_the_extra(monkeypatch):
    for target, lookup in [
        ("vertexai.generative_models", handlers._gm),
        ("vertexai.preview.generative_models", handlers._tool_config_cls),
    ]:
        monkeypatch.setitem(sys.modules, target, None)
        with pytest.raises(ImportError, match="pip install google-cloud-aiplatform"):
            lookup()
    monkeypatch.setitem(sys.modules, "vertexai.preview.generative_models", SimpleNamespace())
    with pytest.raises(ImportError, match="google-cloud-aiplatform"):
        handlers._tool_config_cls()


def test_schema_requires_a_model_and_jsonref(monkeypatch):
    class New(Weather):
        pass

    with pytest.raises(TypeError, match="Expected concrete model class"):
        handlers._create_gemini_json_schema(cast(Any, list[New]))
    monkeypatch.setitem(sys.modules, "jsonref", None)
    with pytest.raises(ConfigurationError, match=r"instructor\[vertexai\]"):
        handlers._create_gemini_json_schema(New)


@pytest.mark.parametrize("bad,reason", [(123, "message content type"), (["ok", object()], "content type in list")])
def test_invalid_message(bad, reason):
    with pytest.raises(ValueError, match="Unsupported " + reason):
        handlers.vertexai_message_parser({"role": "user", "content": bad})


@given(st.integers(0, 100), st.booleans())
@settings(max_examples=12)
def test_native_declarations_preserve_schema_and_config(sample, mixed):
    """3993d584. Optional fields may leave the schema without a required array."""

    class Defaults(Score):
        value: int = sample

    assert handlers._create_gemini_json_schema(Defaults)["required"] == []
    content = ["Paris?", gm.Part.from_text("now")] if mixed else "Paris?"
    request = {"messages": [{"role": "user", "content": content}], "generation_config": {"temperature": sample / 100}}
    assert PARALLEL.prepare_request(None, request) == (None, request)
    for handler in (JSON, TOOLS, PARALLEL):
        hint = cast(Any, Iterable[Weather]) if handler is PARALLEL else Weather
        model, options = handler.prepare_request(hint, request)
        assert [p.text for p in options["contents"][0].parts] == (["Paris?", "now"] if mixed else ["Paris?"])
        if handler is PARALLEL:
            assert isinstance(model, VertexAIParallelBase) and list(model.registry) == ["Weather"]
        else:
            assert model is Weather
        if handler is JSON:
            config = options["generation_config"]._raw_generation_config
            assert config.response_mime_type == "application/json" and config.temperature == pytest.approx(sample / 100)
        else:
            assert options["tools"][0]._raw_tool.function_declarations[0].name == "Weather"
            assert options["tool_config"]._gapic_tool_config.function_calling_config.mode.name == "ANY"
    declarations = handlers._create_vertexai_tool(Iterable[Union[Weather, Score]])._raw_tool.function_declarations
    assert [(d.name, d.description) for d in declarations] == [(c.__name__, c.__doc__) for c in (Weather, Score)]


@given(st.text(max_size=25), st.integers(0, 5))
@settings(max_examples=24)
def test_vertex_parsing_and_retry_keep_the_native_turn(city, n):
    item = Weather(city=city)
    tools = _response(*(gm.Part.from_text("prose") for _ in range(n)), _part(args=item.model_dump()))
    for handler in (JSON, TOOLS, PARALLEL):
        raw = _response(text=item.model_dump_json()) if handler is JSON else tools
        parsed = handler.parse_response(raw, Weather, validation_context={"request_id": "a"}, strict=True)
        assert parsed == item and parsed._raw_response is raw
        previous, correction = handler.handle_reask({"contents": []}, raw, ValueError("city required"))["contents"]
        assert previous is raw.candidates[0].content
        [part] = correction.parts
        if handler is JSON:
            assert "Validation Errors found" in part.text and "city required" in part.text
        else:
            assert part.function_response.name == "Weather"
    scalar = _response(_part(name="Response", args={"content": n}))
    assert TOOLS.parse_response(scalar, cast(Any, ModelAdapter[int])) == n


@pytest.mark.parametrize("raw", [None, _response(), _response(gm.Part.from_text("prose"))])
def test_vertex_missing_tool_is_retryable(raw):
    with pytest.raises(ResponseParsingError) as error:
        handlers.parse_vertexai_tools(Weather, raw)
    assert error.value.raw_response is raw and error.value.mode == "VERTEXAI_TOOLS"
    for handler in (TOOLS, JSON):
        retry = handler.handle_reask({}, raw, ValueError("invalid"))["contents"]
        assert retry[-1].role == "user" and "invalid" in retry[-1].parts[0].text


@pytest.mark.parametrize("tools", [False, True])
@given(cities=st.lists(st.text(max_size=12), min_size=1, max_size=4))
@settings(max_examples=16)
async def test_vertex_streams_skip_metadata_and_preserve_order(asynchronous, tools, cities):
    handler = TOOLS if tools else JSON
    data = {"tasks": [{"city": c} for c in cities]}
    text = json.dumps(data) if tools else json.dumps(data, separators=(",", ":"))
    part = _part(args=data) if tools else _part(text=text)
    events = [object(), SimpleNamespace(candidates=[]), _response(part)]
    assert await collect_chunks(handler, events, asynchronous) == [text]
    rows = handler.parse_response(
        async_items(events) if asynchronous else events,
        IterableModel(Weather),
        validation_context={"request_id": "stream"},
        strict=True,
        stream=True,
    )
    assert [item.city for item in await collect_items(rows, asynchronous)] == cities


async def test_vertex_partial_snapshots(asynchronous):
    chunks = [_response(_part(text=s)) for s in ('{"city":"Par', 'is"}')]
    rows = JSON.parse_response(
        async_items(chunks) if asynchronous else chunks, Partial[Weather], {"id": "q"}, True, True
    )
    assert asynchronous or isinstance(rows, list)
    assert [row.city for row in await collect_items(rows, asynchronous)] == ["Par", "Paris"]


def test_custom_vertex_stream():
    class Stream(Weather):
        @classmethod
        def from_streaming_response(cls, events, stream_extractor, **options):
            assert options == {"context": {"id": "q"}, "strict": False}
            yield cls.model_validate_json("".join(stream_extractor(events)), **options)

    rows = JSON._parse_streaming(Stream, [_response(_part(text='{"city":"Oslo"}'))], {"id": "q"}, False)
    assert rows == [Stream(city="Oslo")]


@given(st.text(max_size=24), st.integers())
def test_parallel_calls_use_known_models_only(city, value):
    model = VertexAIParallelModel(Iterable[Weather | Score])
    for empty in (None, SimpleNamespace(candidates=[])):
        assert list(model.from_response(empty, mode=Mode.VERTEXAI_TOOLS)) == []
    raw = _response(
        SimpleNamespace(text="prose"),
        SimpleNamespace(function_call=None),
        _part(args={"city": city}),
        _part(name="Score", args={"value": value}),
    )
    raw.candidates[:0] = [SimpleNamespace(content=None), *_response().candidates]
    for handler in (TOOLS, PARALLEL):
        assert list(handler.parse_response(raw, model, {"id": "q"}, True)) == [Weather(city=city), Score(value=value)]
    raw.candidates[-1].content.parts.append(_part(name="Unknown"))
    with pytest.raises(ResponseParsingError, match="Unknown"):
        list(model.from_response(raw, mode=Mode.VERTEXAI_TOOLS))


@given(st.text(alphabet="ABCÉ☃", min_size=1, max_size=18), st.binary(min_size=1, max_size=32))
@settings(max_examples=24)
def test_vertex_templates_only_render_native_text_parts(city, data):
    """35ec30c2, c9246bae, f536202e. Preserve binary parts and native contents without a messages key."""

    media = gm.Part.from_data(data, mime_type="image/png")
    turn = gm.Content(role="user", parts=[gm.Part.from_text("{{ city }}"), media, gm.Part.from_text("{{ unit }}")])
    context = {"city": city, "unit": "C"}
    render = Mock(wraps=apply_template)
    direct = templating.process_message(turn, context, render)
    assert [item.args for item in render.call_args_list] == [("{{ city }}", context), ("{{ unit }}", context)]
    [prepared] = handle_templating({"contents": [turn]}, Mode.VERTEXAI_JSON, context=context)["contents"]
    for result in (direct, prepared):
        first, opaque, last = result.parts
        assert result.role == "user" and (first.text, last.text) == (city, "C")
        assert opaque.inline_data.data == data
    assert turn.parts[0].text == "{{ city }}"
