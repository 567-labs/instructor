"""Compatibility tests for deprecated ResponseSchema provider helpers."""

from __future__ import annotations

from types import GenericAlias
from typing import Annotated, Any, cast, get_type_hints
from unittest.mock import Mock

import pytest
from hypothesis import given, strategies as st
from pydantic import Field, ValidationError
from typing_extensions import NotRequired, ReadOnly, Required, TypedDict

from instructor import Mode, Provider
from instructor.v2.core.function_calls import ResponseSchema
from instructor.v2.core.response_model import prepare_response_model


class Answer(ResponseSchema):
    answer: float


@pytest.mark.parametrize("provider", ["openai", "anthropic", "gemini"])
def test_schema_properties_delegate_to_provider_modules(monkeypatch: pytest.MonkeyPatch, provider: str) -> None:
    adapter = Mock(return_value={"provider": provider})
    monkeypatch.setattr(f"instructor.v2.providers.{provider}.schema.generate_{provider}_schema", adapter)
    assert getattr(Answer, f"{provider}_schema") == adapter.return_value
    adapter.assert_called_once_with(Answer)


@pytest.mark.parametrize(
    ("method_name", "mode", "provider"),
    [
        ("parse_tools", Mode.TOOLS, Provider.OPENAI),
        ("parse_functions", Mode.TOOLS, Provider.OPENAI),
        ("parse_json", Mode.JSON, Provider.OPENAI),
        ("parse_responses_tools", Mode.RESPONSES_TOOLS, Provider.OPENAI),
        ("parse_anthropic_tools", Mode.TOOLS, Provider.ANTHROPIC),
        ("parse_anthropic_json", Mode.JSON, Provider.ANTHROPIC),
        ("parse_genai_structured_outputs", Mode.JSON, Provider.GENAI),
        ("parse_genai_tools", Mode.TOOLS, Provider.GENAI),
        ("parse_cohere_json_schema", Mode.JSON_SCHEMA, Provider.COHERE),
        ("parse_bedrock_json", Mode.MD_JSON, Provider.BEDROCK),
        ("parse_bedrock_tools", Mode.TOOLS, Provider.BEDROCK),
        ("parse_gemini_json", Mode.JSON, Provider.GEMINI),
        ("parse_gemini_tools", Mode.TOOLS, Provider.GEMINI),
        ("parse_vertexai_tools", Mode.TOOLS, Provider.VERTEXAI),
        ("parse_vertexai_json", Mode.JSON, Provider.VERTEXAI),
        ("parse_cohere_tools", Mode.TOOLS, Provider.COHERE),
        ("parse_writer_tools", Mode.TOOLS, Provider.WRITER),
        ("parse_writer_json", Mode.MD_JSON, Provider.WRITER),
        ("parse_mistral_structured_outputs", Mode.JSON_SCHEMA, Provider.MISTRAL),
    ],
)
def test_provider_parse_helpers_delegate_to_registry(
    monkeypatch: pytest.MonkeyPatch, method_name: str, mode: Mode, provider: Provider
) -> None:
    parse = Mock()
    monkeypatch.setattr(Answer, "_parse_with_registry", classmethod(parse))
    completion = object()
    context = {"source": "compat"}
    options = {} if method_name == "parse_vertexai_tools" else {"strict": True}
    assert getattr(Answer, method_name)(completion, validation_context=context, **options) is parse.return_value
    warning = parse.call_args.kwargs["warning"]
    assert method_name in warning and f"provider=Provider.{provider.name}, mode=Mode.{mode.name}" in warning
    parse.assert_called_once_with(
        Answer,
        completion,
        mode=mode,
        provider=provider,
        validation_context=context,
        strict=bool(options),
        warning=warning,
    )


class OptionalUser(TypedDict):
    name: str
    age: NotRequired[int]


class PartialUser(TypedDict, total=False):
    nickname: str
    user_id: Required[int]


def _record_model(hint: Any, as_list: bool) -> Any:
    annotation: Any = GenericAlias(list, hint) if as_list else hint
    wrapped = cast(Any, prepare_response_model(annotation))
    return wrapped.task_type if as_list else wrapped


@pytest.mark.parametrize("as_list", [False, True])
@pytest.mark.parametrize(("hint", "data"), [(OptionalUser, {"name": "Ada"}), (PartialUser, {"user_id": 1})])
def test_prepare_response_model_preserves_typed_dict_key_semantics(as_list, hint, data) -> None:
    model = _record_model(hint, as_list)
    assert {k for k, f in model.model_fields.items() if f.is_required()} == data.keys()
    result = model(**data)
    assert result.model_dump(exclude_unset=True) == data
    assert all(result.get(key) == value for key, value in data.items())
    assert result.get("absent", 1) == 1


_KEYS = ("label", "_flag", "field_flag", "model_dump", "keys", "get", "items", "values")


@given(st.dictionaries(st.sampled_from(_KEYS), st.integers() | st.none()), st.booleans())
def test_optional_record_reads_match_python_keys(data, as_list):
    """f530ca0f, 06a49e78. Key reads, attributes and Pydantic iteration survive omitted and reserved names."""
    hint = cast(Any, TypedDict)("Record", dict.fromkeys(_KEYS, int | None), total=False)
    record = _record_model(hint, as_list).model_validate(data)
    assert {k: record[k] for k in _KEYS if k in record} == data
    assert dict(iter(record)) == record.model_dump()
    assert ("get", record.get) in record
    for name in ("get", "keys", "items", "values"):
        assert getattr(record, name) == data.get(name)
    assert record.model_dump(round_trip=True) == data


_Count = Annotated[int, Field(gt=0, description="Inner count")]


class Qualifiers(TypedDict):
    plain: ReadOnly[int]
    required_outer: Required[ReadOnly[int]]
    required_inner: ReadOnly[Required[int]]
    optional_outer: NotRequired[ReadOnly[int]]
    optional_inner: ReadOnly[NotRequired[int]]
    positive: ReadOnly[_Count]
    bounded: Annotated[ReadOnly[_Count], Field(lt=10, description="A count")]


@pytest.mark.parametrize("total", [True, False])
@pytest.mark.parametrize("as_list", [True, False])
@pytest.mark.parametrize("role,annotation", get_type_hints(Qualifiers, include_extras=True).items())
@pytest.mark.parametrize("key", ["value", "_id"])
def test_readonly_fields_preserve_requiredness_and_bounds(role, annotation, total, as_list, key):
    hint = cast(Any, TypedDict)("Record", {key: annotation}, total=total)
    model = _record_model(hint, as_list)
    required = role.startswith("required") or (total and not role.startswith("optional"))
    schema = model.model_json_schema()
    field = schema["properties"][key]
    assert field["type"] == "integer"
    assert (key in schema.get("required", [])) is required
    assert next(iter(model.model_fields.values())).is_required() is required
    valid = model.model_validate({key: 3})
    assert valid[key] == 3 and valid.model_dump(by_alias=True) == {key: 3}
    assert model.model_validate_json(valid.model_dump_json(round_trip=True)) == valid

    invalid: list[dict] = [{key: "invalid"}]
    if required:
        invalid.append({})
    else:
        assert model.model_validate({}).model_dump(round_trip=True) == {}
    if role in ("positive", "bounded"):
        assert field["exclusiveMinimum"] == 0
        invalid.append({key: 0})
    if role == "bounded":
        assert (field["exclusiveMaximum"], field["description"]) == (10, "A count")
        invalid.append({key: 10})
    for payload in invalid:
        with pytest.raises(ValidationError):
            model.model_validate(payload)
