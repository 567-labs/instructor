"""Coverage tests for v2 response-schema and response-model edge cases."""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from types import GenericAlias, SimpleNamespace
from typing import Any, ForwardRef, cast, get_args
from unittest.mock import AsyncMock, Mock

import pytest
from anthropic.types import TextBlock
from hypothesis import given, strategies as st
from openai.types.responses import ResponseFunctionToolCall
from pydantic import BaseModel, ValidationError, ValidationInfo, field_validator
from typing_extensions import TypedDict

from instructor.v2.core import response_model as response_model_module
from instructor.v2.core.errors import IncompleteOutputException, MultimodalError
from instructor.v2.core.exceptions import RegistryError, RegistryValidationMixin, ValidationContextError
from instructor.v2.core.function_calls import (
    ResponseSchema,
    _extract_text_content,
    _handle_incomplete_output,
    _validate_model_from_json,
)
from instructor.v2.core.mode import Mode
from instructor.v2.core.providers import Provider
from instructor.v2.core.response_model import prepare_response_model
from instructor.v2.core.schema import generate_gemini_schema
from instructor.v2.dsl.iterable import IterableBase
from instructor.v2.providers.openai.handlers import OpenAIToolsHandler
from tests.coverage._anthropic import message, tool
from tests.coverage._openai import chat_completion, tool_call


class Answer(ResponseSchema):
    value: int

    @field_validator("value")
    @classmethod
    def validate_context(cls, value: int, info: ValidationInfo) -> int:
        if info.context is not None:
            assert info.context["source"] == "coverage"
            return value + info.context.get("offset", 0)
        return value


class Row(TypedDict):
    value: int


def _text(text: str):
    return message(TextBlock(text=text, type="text"))


def _tool():
    return message(tool("Answer", {"value": 7}), stop_reason="tool_use")


def test_incomplete_openai_and_anthropic_outputs_keep_last_completion() -> None:
    openai_completion = chat_completion(content="partial", finish_reason="length")
    with pytest.raises(IncompleteOutputException) as openai_error:
        _handle_incomplete_output(openai_completion)
    assert openai_error.value.last_completion is openai_completion

    anthropic_completion = _text("partial").model_copy(update={"stop_reason": "max_tokens"})
    with pytest.raises(IncompleteOutputException) as anthropic_error:
        _handle_incomplete_output(anthropic_completion)
    assert anthropic_error.value.last_completion is anthropic_completion


def test_completed_openai_and_anthropic_outputs_are_not_reported_as_incomplete() -> None:
    openai_completion = chat_completion(content="complete", finish_reason="stop")
    anthropic_completion = _text("complete")

    assert _handle_incomplete_output(openai_completion) is None
    assert _handle_incomplete_output(anthropic_completion) is None


def test_extract_text_content_returns_empty_for_anthropic_tool_only_response() -> None:
    completion = _tool()

    assert completion.content[0].type == "tool_use"
    assert _extract_text_content(completion) == ""


@pytest.mark.parametrize(
    "completion",
    [
        {"output": None},
        {"output": {"message": None}},
        {"output": {"message": {"content": "not-a-list"}}},
        {"output": {"message": {"content": []}}},
        {"output": {"message": {"content": [None]}}},
    ],
)
def test_extract_text_content_tolerates_malformed_bedrock_responses(completion: dict[str, Any]) -> None:
    assert _extract_text_content(completion) == ""


@given(st.integers(-(2**31), 2**31 - 1))
def test_model_and_type_adapter_preserve_strict_pydantic_validation_errors(n: int):
    """b6a47d92. Retries need the original structured validation error."""
    assert _validate_model_from_json(list[int], f'["{n}", 2]', strict=False) == [n, 2]
    assert _validate_model_from_json(list[int], f"[{n}, 2]", strict=True) == [n, 2]
    for cls, value, loc in [(list[int], f'["{n}"]', (0,)), (Answer, f'{{"value":"{n}"}}', ("value",))]:
        with pytest.raises(ValidationError) as exc:
            _validate_model_from_json(cls, value, strict=True)
        assert exc.value.errors()[0]["loc"] == loc


@pytest.mark.parametrize(
    ("method_name", "completion"),
    [
        ("parse_anthropic_tools", _tool()),
        ("parse_anthropic_json", _text('{"value": 7}')),
        ("parse_functions", chat_completion(function_call=("Answer", '{"value": 7}'))),
        (
            "parse_responses_tools",
            SimpleNamespace(
                output=[
                    ResponseFunctionToolCall(
                        type="function_call", id="fc_1", call_id="call_1", name="Answer", arguments='{"value": 7}'
                    )
                ]
            ),
        ),
        ("parse_tools", chat_completion(tool_calls=[tool_call("Answer", '{"value": 7}')])),
        ("parse_json", chat_completion(content='{"value": 7}')),
    ],
)
def test_legacy_parsers_accept_real_provider_response_shapes(method_name: str, completion: Any) -> None:
    with pytest.warns(DeprecationWarning) as warnings:
        parsed = getattr(Answer, method_name)(completion, validation_context={"source": "coverage"}, strict=True)

    [warning] = warnings
    assert f"{method_name} is deprecated" in str(warning.message)
    assert isinstance(parsed, Answer)
    assert parsed.value == 7


def test_registry_parser_without_warning_validates_response_and_context() -> None:
    completion = chat_completion(tool_calls=[tool_call("Answer", '{"value": 7}')])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        parsed = Answer._parse_with_registry(
            completion,
            mode=Mode.TOOLS,
            provider=Provider.OPENAI,
            validation_context={"source": "coverage"},
            strict=True,
        )

    assert isinstance(parsed, Answer)
    assert parsed.value == 7
    assert not any(isinstance(item.message, DeprecationWarning) for item in caught)


def test_multimodal_error_with_only_file_path_preserves_context() -> None:
    error = MultimodalError("Unable to read file", file_path="/tmp/report.pdf")

    assert error.content_type is None
    assert error.file_path == "/tmp/report.pdf"
    assert str(error) == "Unable to read file (file: /tmp/report.pdf)"


@given(st.lists(st.integers(), max_size=12))
def test_prepare_response_model_keeps_model_lists_and_converts_typed_dicts(numbers):
    """1d0ab9f2. Iterable envelopes keep the declared members and validate every item in order."""
    for declared in (list[Answer], Iterable[Row]):
        prepared = prepare_response_model(declared)
        assert prepared is not None and issubclass(prepared, IterableBase) and issubclass(prepared, BaseModel)
        annotation = prepared.model_fields["tasks"].annotation
        assert (
            annotation == list[Answer] if declared == list[Answer] else issubclass(get_args(annotation)[0], BaseModel)
        )
        reply = prepared.model_validate({"tasks": [{"value": str(i)} for i in numbers]})
        assert reply.model_dump()["tasks"] == [{"value": i} for i in numbers]


def test_prepare_response_model_preserves_model_list_when_type_is_broadly_classified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_list = list[Answer]
    original = response_model_module.is_simple_type
    monkeypatch.setattr(
        response_model_module, "is_simple_type", lambda typehint: typehint == model_list or original(typehint)
    )

    prepared = prepare_response_model(model_list)

    assert prepared is not None
    assert issubclass(prepared, IterableBase)
    assert issubclass(prepared, BaseModel)
    assert prepared.model_fields["tasks"].annotation == list[Answer]


def test_prepare_response_model_rejects_unparameterized_and_forward_types() -> None:
    with pytest.raises(ValueError, match="must be parameterized"):
        prepare_response_model(cast(type[Any], GenericAlias(Iterable, ())))

    with pytest.raises(TypeError, match="subclass of pydantic.BaseModel"):
        prepare_response_model(cast(type[Any], ForwardRef("MissingModel")))


@given(st.integers(min_value=-100, max_value=100), st.booleans())
def test_gemini_schema_uses_the_supported_google_type(value: int, required: bool) -> None:
    """3993d584. The schema can omit required, and validation preserves JSON types in strict mode."""
    from google.genai.types import FunctionDeclaration

    from instructor import response_schema
    from instructor.v2.providers.genai.handlers import parse_genai_structured_outputs

    class OptionalAnswer(Answer):
        value: int = 0

    model = Answer if required else OptionalAnswer
    declaration = generate_gemini_schema(model)
    assert isinstance(declaration, FunctionDeclaration) and declaration.name == model.__name__
    assert declaration.parameters == response_schema(model).gemini_schema.parameters
    assert declaration.parameters and bool(declaration.parameters.required) is required
    result = parse_genai_structured_outputs(model, SimpleNamespace(text=f'{{"value":{value}}}'), strict=True)
    assert result.model_dump() == {"value": value}
    with pytest.raises(ValidationError):
        parse_genai_structured_outputs(model, SimpleNamespace(text=f'{{"value":"{value}"}}'), strict=True)


def test_mode_handler_repr_names_the_concrete_handler() -> None:
    assert repr(OpenAIToolsHandler()) == "<OpenAIToolsHandler>"


def test_registry_validation_reports_provider_mode_and_available_modes() -> None:
    with pytest.raises(RegistryError) as error:
        RegistryValidationMixin.validate_mode_registration(Provider.ANTHROPIC, Mode.RESPONSES_TOOLS)

    message = str(error.value)
    assert "RESPONSES_TOOLS" in message
    assert "ANTHROPIC" in message
    assert "Available modes:" in message
    assert "OPENAI" in message


@given(value=st.integers())
async def test_legacy_context_reaches_both_template_and_validator_without_leaking(asynchronous, value):
    """a6803a28, 8ced667c. Patched sync and async calls must pass context to Pydantic."""

    from instructor import patch
    from tests.coverage._streams import resolve

    context = {"source": "coverage", "n": value, "offset": 1}
    raw = chat_completion(tool_calls=[tool_call("Answer", {"value": value})])
    send = (AsyncMock if asynchronous else Mock)(return_value=raw)
    create = patch(create=send)
    messages = [{"role": "user", "content": "{{ source }} {{ n }}"}]
    with pytest.warns(DeprecationWarning, match="'validation_context' is deprecated"):
        answer = await resolve(
            create(response_model=Answer, messages=messages, validation_context=context), asynchronous
        )
    assert answer.value == value + 1
    assert send.call_args.kwargs["messages"][0]["content"] == f"coverage {value}"
    assert {"validation_context", "context"}.isdisjoint(send.call_args.kwargs)
    with pytest.raises(ValidationContextError, match="Cannot provide both"):
        await resolve(create(response_model=Answer, context={}, validation_context=context), asynchronous)
    send.assert_called_once()
    assert RegistryValidationMixin.validate_context_parameters(context, None) is context
