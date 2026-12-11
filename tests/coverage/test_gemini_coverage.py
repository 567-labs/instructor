from __future__ import annotations

import json
import sys
from collections.abc import Generator
from copy import deepcopy
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, Mock

import pytest
from google.genai import types
from hypothesis import example, given, settings, strategies as st
from pydantic import BaseModel, ValidationError

from instructor.v2.core.client import AsyncInstructor, Instructor
from instructor.v2.core.errors import ClientError, ConfigurationError, ModeError, ResponseParsingError
from instructor.v2.core.mode import Mode
from instructor.v2.core.providers import Provider
from instructor.v2.dsl.iterable import IterableBase, IterableModel
from instructor.v2.dsl.partial import Partial, PartialBase
from instructor.v2.dsl.simple_type import ModelAdapter
from instructor.v2.providers import gemini
from instructor.v2.providers.gemini import client as gemini_client, handlers, schema, templating, utils
from instructor.v2.providers.genai.handlers import GenAIStructuredOutputsHandler, GenAIToolsHandler
from tests.coverage._streams import async_items, collect_chunks, collect_items, resolve


class Answer(BaseModel):
    """A small structured answer returned by Gemini."""

    value: int


class LegacyModel:
    def __init__(self):
        self.generate_content = Mock(return_value=SimpleNamespace(text='{"value":7}'))
        self.generate_content_async = AsyncMock(return_value=SimpleNamespace(text='{"value":9}'))


@dataclass
class Part:
    text: str | None = None
    function_call: Any = None
    function_response: Any = None


@dataclass
class FunctionCall:
    name: str = "Answer"
    args: Any = None
    to_dict = staticmethod(vars)


@dataclass
class ProtoCall:
    value: dict[str, Any] | Exception

    def to_dict(self):
        if isinstance(self.value, Exception):
            raise self.value
        return self.value


class UnexpectedCompletionError:
    @property
    def candidates(self) -> list[Any]:
        raise RuntimeError("unexpected candidate failure")


class Completion:
    def __init__(self, text=None, *parts):
        self.parts = list(parts)
        self.candidates = [SimpleNamespace(content=SimpleNamespace(parts=self.parts))]
        self._text = text

    @property
    def text(self):
        if isinstance(self._text, Exception):
            raise self._text
        return self._text


TOOLS = handlers.GeminiToolsHandler()
JSON = handlers.GeminiJSONHandler()


def response(call):
    return Completion(None, Part(function_call=call))


def test_blocked_response_can_still_be_corrected():
    class Blocked:
        @property
        def parts(self):
            raise ValueError("blocked")

        text = parts

    for handler in (TOOLS, JSON):
        [turn] = handler.handle_reask({}, Blocked(), ValueError("bad schema"))["contents"]
        assert turn["role"] == "user" and "bad schema" in turn["parts"][0]


def _install_legacy_types(monkeypatch):
    legacy = SimpleNamespace(FunctionCall=FunctionCall, FunctionResponse=SimpleNamespace, Part=Part)
    monkeypatch.setitem(sys.modules, "google.ai.generativelanguage", legacy)
    monkeypatch.setitem(sys.modules, "google.generativeai.types", SimpleNamespace(FunctionDeclaration=SimpleNamespace))


def test_incomplete_genai_turns_reject_missing_keys():
    for turn in ({"role": "user"}, {"content": "hi"}, {}):
        with pytest.raises(AssertionError, match="role and content"):
            utils.convert_to_genai_messages([turn])


def test_gemini_package_exports_factory_lazily_and_rejects_unknown_name() -> None:
    assert gemini.__getattr__("from_gemini") is gemini_client.from_gemini

    with pytest.raises(AttributeError, match="missing_factory"):
        gemini.__getattr__("missing_factory")


def test_gemini_factory_reports_unsupported_mode_and_missing_or_invalid_client(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ModeError) as mode_error:
        gemini_client.from_gemini(object(), mode=Mode.JSON_SCHEMA)
    assert mode_error.value.provider == Provider.GEMINI.value
    assert Mode.JSON_SCHEMA.value == mode_error.value.mode
    assert Mode.TOOLS.value in mode_error.value.valid_modes

    for sdk, error in (
        (None, "google-generativeai is not installed"),
        (SimpleNamespace(GenerativeModel=LegacyModel), "Got: object"),
        (SimpleNamespace(), "genai.GenerativeModel"),
    ):
        monkeypatch.setattr(gemini_client, "genai", sdk)
        with pytest.raises(ClientError, match=error):
            gemini_client.from_gemini(object())


async def test_gemini_factory_binds_generation_mode(monkeypatch, asynchronous):
    monkeypatch.setattr(gemini_client, "genai", SimpleNamespace(GenerativeModel=LegacyModel))
    native = LegacyModel()
    client = gemini_client.from_gemini(native, use_async=asynchronous, trace_id="trace")
    assert type(client) is (AsyncInstructor if asynchronous else Instructor)
    assert client.client is native and client.provider is Provider.GEMINI and client.mode is Mode.MD_JSON
    result = await resolve(client.create(Answer, [{"role": "user", "content": "extract"}], max_retries=1), asynchronous)
    assert result.value == (9 if asynchronous else 7)
    call = native.generate_content_async if asynchronous else native.generate_content
    request = call.call_args.kwargs
    assert request["trace_id"] == "trace"
    assert request["generation_config"]["response_mime_type"] == "application/json"
    assert request["contents"][0]["parts"][-1] == "extract"


def test_legacy_schema_generation_maps_optional_and_enum_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_legacy_types(monkeypatch)

    from instructor import ResponseSchema

    class Choice(ResponseSchema):
        """A documented legacy function."""

        status: str | None
        category: str

    with pytest.warns(DeprecationWarning, match="generate_gemini_schema is deprecated"):
        declaration = schema.generate_gemini_schema(Choice)

    assert Choice.gemini_schema is declaration
    assert (declaration.name, declaration.description) == ("Choice", Choice.__doc__)
    assert declaration.parameters["properties"]["status"] == {"nullable": True, "type": "string"}
    assert set(declaration.parameters["required"]) == {"status", "category"}
    schema.generate_gemini_schema.cache_clear()
    monkeypatch.setitem(sys.modules, "google.generativeai.types", None)
    with pytest.warns(DeprecationWarning), pytest.raises(ImportError, match="Please install google-genai instead"):
        schema.generate_gemini_schema(Choice)


@given(text=st.text(min_size=1, max_size=24), n=st.integers(0, 5), value=st.integers(-999, 999))
@settings(max_examples=25)
async def test_parse_stream_and_retry_agree_on_the_tool_after_prose(asynchronous, text, n, value):
    raw = Completion(text, Part(text=text), *[Part(function_call=FunctionCall("")) for _ in range(n)])
    error = ValueError("invalid argument")
    original = {"contents": [{"role": "user", "parts": ["question"]}]}
    before = deepcopy(original)
    prompt = JSON.handle_reask(original, raw, error)["contents"][-1]["parts"][0]
    assert text in prompt and str(error) in prompt
    _, prose, user = TOOLS.handle_reask(original, raw, error)["contents"]
    assert prose == {"role": "model", "parts": [text]}
    assert user["role"] == "user" and str(error) in user["parts"][0]
    assert await collect_chunks(TOOLS, [raw], asynchronous) == []

    call = FunctionCall("Answer", {"value": value})
    raw.parts.append(Part(function_call=call))
    parsed = TOOLS.parse_response(raw, Answer, strict=True)
    assert parsed.value == value and parsed._raw_response is raw
    assert await collect_chunks(TOOLS, [raw], asynchronous) == [json.dumps(call.args)]
    call.args = {"value": "wrong"}
    with pytest.MonkeyPatch.context() as patch:
        _install_legacy_types(patch)
        turns = TOOLS.handle_reask(original, raw, error)["contents"]
    assert [turn["role"] for turn in turns] == ["user", "model", "function", "user"]
    assert original == before and turns[0] == original["contents"][0]
    assert turns[1]["parts"] == [call]
    result = turns[2]["parts"][0].function_response
    assert result.name == call.name and result.response == {"error": f"Validation Error(s) found:\n{error}"}
    assert "fix the errors" in turns[3]["parts"][0]


@given(st.integers())
def test_legacy_parsers_distinguish_json_strictness_and_protobuf(value):
    raw = Completion(f'```json\n{{"value": {value}}}\n```')
    result = JSON.parse_response(raw, Answer, strict=True)
    assert result.value == value and result._raw_response is raw
    payload = {"value": str(value)}
    with pytest.raises(ValidationError, match="valid integer"):
        handlers.parse_gemini_json(Answer, Completion(json.dumps(payload)), strict=True)
    assert TOOLS.parse_response(response(ProtoCall({"args": payload})), Answer, strict=False).value == value


@pytest.mark.parametrize(
    ("mode", "raw", "message"),
    [
        ("JSON", Completion(ValueError()), "blocked"),
        ("TOOLS", SimpleNamespace(candidates=[]), "No tool call found"),
        ("TOOLS", response(ProtoCall(ValueError())), "No tool call args"),
    ],
)
def test_parse_errors_keep_the_legacy_mode_and_completion(mode, raw, message):
    parse = handlers.parse_gemini_tools if mode == "TOOLS" else handlers.parse_gemini_json
    with pytest.raises(ResponseParsingError, match=message) as err:
        parse(Answer, raw)
    assert err.value.mode == "GEMINI_" + mode and err.value.raw_response is raw


@pytest.mark.parametrize(
    "raw", [UnexpectedCompletionError(), response(ProtoCall(RuntimeError("unexpected conversion failure")))]
)
def test_unrelated_tool_failures_propagate(raw):
    with pytest.raises(RuntimeError, match="unexpected"):
        handlers.parse_gemini_tools(Answer, raw)


@given(text=st.text(min_size=1, max_size=28))
@settings(max_examples=16)
async def test_stream_skips_missing_data_and_uses_candidate_text(asynchronous, text):
    """11ed2eae. Missing SDK text and finish events must not erase valid chunks."""
    empty = [SimpleNamespace(), SimpleNamespace(candidates=[]), Completion()]
    assert await collect_chunks(TOOLS, [*empty, response(ProtoCall({"name": "Answer"}))], asynchronous) == []
    chunks = [
        Completion(text),
        Completion(AttributeError(), Part(text="")),
        *empty,
        Completion(ValueError(), Part(text=text)),
        Completion(ValueError("requires a valid `Part`"), Part()),
    ]
    for handler in (JSON, GenAIStructuredOutputsHandler()):
        assert await collect_chunks(handler, chunks, asynchronous) == [text, text]
        for error, part in ((ValueError, Part()), (RuntimeError, Part(text=text))):
            with pytest.raises(error, match="unrelated"):
                await collect_chunks(handler, [Completion(error("unrelated"), part)], asynchronous)


@pytest.mark.parametrize("handler", [JSON, TOOLS], ids=["json", "tools"])
async def test_streamed_tasks(handler, asynchronous):
    schema = IterableModel(Answer)
    assert issubclass(schema, IterableBase)
    data = {"tasks": [{"value": 1}, {"value": 4}]}
    raw = response(FunctionCall(args=data)) if handler is TOOLS else Completion(json.dumps(data))
    events = async_items([raw]) if asynchronous else [raw]
    rows = handler.parse_response(events, schema, {"source": "stream"}, strict=True, stream=True)
    if not asynchronous:
        assert isinstance(rows, Generator)
    assert [row.value for row in await collect_items(rows, asynchronous)] == [1, 4]


def test_custom_stream_and_partial_results():
    class Custom(Answer):
        @classmethod
        def from_streaming_response(cls, response, stream_extractor, **options):
            assert options == {"context": {"source": "custom"}, "strict": False}
            yield cls.model_validate_json("".join(stream_extractor(response)))

    events = [Completion('{"value":'), Completion(" 2}")]
    partial = JSON.parse_response(events, Partial[Answer], stream=True)
    assert isinstance(partial, list) and partial[-1].value == 2
    [row] = JSON._parse_streaming(Custom, events, {"source": "custom"}, False)
    assert row.value == 2
    assert JSON.parse_response(Completion('{"content":6}'), cast(type[BaseModel], ModelAdapter[int])) == 6
    opaque = {"value": 9}
    assert JSON._finalize(Answer, Completion(), opaque) is opaque


@given(st.permutations(["string", "boolean", "integer", "number"]), st.lists(st.text(max_size=16), max_size=8))
@example(["string", "number", "integer", "boolean"], ["ready", "done"])
def test_google_flattens_only_optional_unions(kinds, labels):
    score = {"anyOf": [{"type": k} for k in kinds[:2]]}
    count = {"anyOf": [{"type": k} for k in kinds[2:]]}
    status = {"type": "string", "enum": labels}
    optional = {"anyOf": [{"type": kinds[0]}, {"type": "null"}]}
    props = dict(score=score, count=count, status=status, optional=optional)
    expected = dict(props, optional=dict(type=kinds[0], nullable=True), status=dict(status, format="enum"))
    obj = dict(type="object", properties=props, required=["status", "optional", "score"])
    assert utils.map_to_gemini_function_schema(obj) == dict(obj, properties=expected)


def test_gemini_schema_mapping_surfaces_unsupported_union_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(utils, "verify_no_unions", lambda _schema: False)
    with pytest.raises(ValueError, match="Gemini does not support Union types"):
        utils.map_to_gemini_function_schema(Answer.model_json_schema())


@pytest.mark.parametrize("legacy", [True, False])
def test_legacy_safety_defaults_use_one_sdk(monkeypatch, legacy):
    monkeypatch.setitem(sys.modules, "google.genai.types", None)
    monkeypatch.setitem(sys.modules, "google.generativeai.types", types if legacy else None)
    categories = ["HARM_CATEGORY_HATE_SPEECH", "HARM_CATEGORY_HARASSMENT", "HARM_CATEGORY_DANGEROUS_CONTENT"]
    assert utils._default_safety_thresholds.__wrapped__() == (
        dict.fromkeys(categories, "BLOCK_ONLY_HIGH") if legacy else None
    )


def test_gemini_model_schema_and_generation_config_accept_compatibility_shapes() -> None:
    class SchemaHolder:
        model_json_schema = {"type": "object", "properties": {}}

    assert utils._get_model_schema(SchemaHolder) == {"type": "object", "properties": {}}

    default_thresholds = utils.update_genai_kwargs({"safety_settings": ()}, {})
    assert default_thresholds["safety_settings"]
    assert all(
        setting["threshold"] is types.HarmBlockThreshold.OFF for setting in default_thresholds["safety_settings"]
    )

    legacy_kwargs = utils.update_gemini_kwargs({"generation_config": {"max_tokens": None, "temperature": 0.5}})
    assert "contents" not in legacy_kwargs
    assert "max_output_tokens" not in legacy_kwargs["generation_config"]
    assert legacy_kwargs["generation_config"]["temperature"] == 0.5


@pytest.mark.parametrize(
    ("message", "error"),
    [
        ({"role": "assistant", "content": "hi"}, "role: assistant"),
        ({"role": "user", "content": [object()]}, "content item type"),
        ({"role": "user", "content": 42}, "content type"),
        (42, "message type"),
    ],
)
def test_genai_rejects_invalid_messages(message, error):
    with pytest.raises(ValueError, match="Unsupported " + error):
        utils.convert_to_genai_messages([message])


@given(st.text(min_size=1, max_size=40), st.integers(1, 1000), st.booleans())
@settings(max_examples=24)
def test_legacy_preparation_preserves_caller_messages_and_config(text, limit, system):
    """03bf7803, 36394b83. Add schema instructions even without initial turns. Never change shared requests."""
    turns = [{"role": "user", "content": text}]
    if system:
        turns.insert(0, {"role": "system", "content": "keep it brief"})
    options = dict(messages=turns, generation_config={"max_tokens": limit})
    before = deepcopy(options)
    for prepare in (utils.handle_gemini_json, utils.handle_gemini_tools):
        model, raw = prepare(None, options)
        assert model is None and raw["contents"][0]["parts"][-1] == text
        assert raw["generation_config"]["max_output_tokens"] == limit
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Answer, "gemini_schema", {"name": "Answer"}, raising=False)
        model, tools = TOOLS.prepare_request(Answer, options)
        assert model is Answer and tools["tools"] == [{"name": "Answer"}]
        assert tools["tool_config"]["function_calling_config"] == dict(mode="ANY", allowed_function_names=["Answer"])
    model, req = utils.handle_gemini_json(Answer, options)
    instructions, body = req["contents"][0]["parts"]
    assert model is Answer and body == text and "json_schema" in instructions
    assert ("keep it brief" in instructions) == system
    model, synthetic = utils.handle_gemini_json(Answer, {"messages": []} if system else {})
    assert model is Answer and synthetic["contents"][0]["role"] == "user"
    assert "json_schema" in synthetic["contents"][0]["parts"][0]
    assert req["generation_config"]["response_mime_type"] == "application/json"
    assert options == before


@pytest.mark.parametrize("make", [utils.handle_gemini_json, utils.handle_gemini_tools])
def test_legacy_model_override_is_rejected(make):
    with pytest.raises(ConfigurationError, match="must be set while patching"):
        make(Answer, {"model": "gemini-pro"})


@pytest.mark.parametrize("tools", [False, True])
@given(limit=st.integers(1, 1000), explicit=st.booleans())
@settings(max_examples=12)
def test_genai_prepares_raw_and_streaming_requests(tools, limit, explicit):
    """187517bf, d670d1b6, ee7c522f. Raw calls omit a schema. Streaming wraps the model and keeps native settings."""
    prepare = utils.handle_genai_tools if tools else utils.handle_genai_structured_outputs
    options: dict[str, Any] = dict(
        messages=[dict(role="user", content="hello")], generation_config={"max_tokens": limit}
    )
    if explicit:
        options["messages"].insert(0, dict(role="system", content="ignored"))
        options["system"] = "explicit"
    handler = GenAIToolsHandler() if tools else GenAIStructuredOutputsHandler()
    for make in (prepare, handler.prepare_request):
        model, raw = make(None, {**options, "temperature": 0.2})
        assert model is None and raw["contents"][0].parts[0].text == "hello"
        assert "system" not in raw and "temperature" not in raw
        assert raw["config"].max_output_tokens == limit
        assert raw["config"].system_instruction == ("explicit" if explicit else None)
    model, req = prepare(Answer, dict(stream=True, messages=[], config={"thinking_config": {"thinking_budget": limit}}))
    config = req["config"]
    assert model and issubclass(model, PartialBase)
    assert config.thinking_config.thinking_budget == limit and config.system_instruction is None
    if tools:
        declaration = config.tools[0].function_declarations[0]
        assert (
            declaration.name == model.__name__ and declaration.parameters.properties["value"].type is types.Type.INTEGER
        )
        assert config.tool_config.function_calling_config.mode is types.FunctionCallingConfigMode.ANY
    else:
        assert config.response_mime_type == "application/json" and config.response_schema is model


def test_genai_tools_preserve_native_models_and_raw_conversion_hook(monkeypatch):
    hook = Mock(return_value={"contents": []})
    monkeypatch.setattr(utils, "handle_genai_message_conversion", hook)
    assert utils.handle_genai_tools(None, {}, True) == (None, hook.return_value)
    hook.assert_called_once_with({}, autodetect_images=True)
    monkeypatch.setattr(types, "GenerateContentConfig", SimpleNamespace)
    _, prepared = utils.handle_genai_tools(Answer, {})
    assert isinstance(prepared["config"].tools[0], types.Tool)
    assert isinstance(prepared["config"].tool_config, types.ToolConfig)


def test_gemini_compatibility_helpers_keep_vertex_passthrough_and_genai_reask() -> None:
    kwargs = {"messages": [{"role": "user", "content": "hello"}]}
    for prepare in (utils.handle_vertexai_tools, utils.handle_vertexai_json):
        model, request = prepare(None, kwargs)
        assert model is None and request is kwargs

    call = types.FunctionCall(name="Answer", args={"value": "wrong"})
    model_content = types.Content(role="model", parts=[types.Part(function_call=call)])
    response = SimpleNamespace(candidates=[SimpleNamespace(content=model_content)])
    reasked = utils.reask_genai_tools(
        {"contents": [types.Content(role="user", parts=[types.Part.from_text(text="hi")])]},
        response,
        ValueError("value must be an integer"),
    )
    assert reasked["contents"][1] is model_content
    function_response = reasked["contents"][2].parts[0].function_response
    assert function_response.name == "Answer"
    assert "value must be an integer" in function_response.response["error"]


def test_gemini_templating_updates_text_parts_and_preserves_media_parts() -> None:
    media = object()
    message = {"role": "user", "parts": ["hello {{ name }}", media]}

    result = templating.process_message(
        message, {"name": "Gemini"}, lambda text, context: text.replace("{{ name }}", context["name"])
    )

    assert result is message
    assert result["parts"] == ["hello Gemini", media]
    assert templating.process_message({"role": "user"}, {}, lambda text, _: text) == {"role": "user"}
