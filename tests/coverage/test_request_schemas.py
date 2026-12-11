"""Schemas can be edited by SDKs and hooks without affecting later requests."""

from copy import deepcopy
from typing import Annotated, Any

import pytest
from hypothesis import given, settings, strategies as st
from pydantic import BaseModel, ConfigDict, Field, create_model

from instructor.cache import AutoCache, _canonical_cache_value, load_cached_response, store_cached_response
from instructor.v2.core.response_model import prepare_response_model
from instructor.v2.core.wire_schema import schema_instruction, wire_schema
from instructor.v2.providers.anthropic.handlers import AnthropicToolsHandler
from instructor.v2.providers.mistral.handlers import MistralToolsHandler
from instructor.v2.providers.openai.handlers import OpenAIResponsesToolsHandler, OpenAIToolsHandler
from tests.coverage._streams import partial_api


class Row(BaseModel):
    value: int


class Rows(BaseModel):
    rows: list[Row]


@pytest.mark.parametrize(
    "handler", [OpenAIToolsHandler, MistralToolsHandler, AnthropicToolsHandler, OpenAIResponsesToolsHandler]
)
@given(st.text(max_size=40))
def test_nested_mutation_is_local_to_one_call(handler: Any, injected: str) -> None:
    prepare = handler().prepare_request
    _, first = prepare(Rows, {"messages": []})
    tool = first["tools"][0]
    original = deepcopy(tool)
    spec = tool.get("function", tool)
    schema = spec.get("parameters", spec.get("input_schema"))
    schema["$defs"]["Row"]["properties"]["value"]["description"] = injected
    _, second = prepare(Rows, {"messages": []})
    assert second["tools"][0] == original


@given(st.integers(1, 999), st.text(max_size=15))
@settings(max_examples=20)
def test_rebuild_invalidates_schema_and_snapshot_without_changing_a_subclass(n, text):
    class Editable(BaseModel):
        count: int

    class Child(Editable):
        label: str

    for cls in (Editable, Child):
        assert "count" in wire_schema(cls)["required"]
        (item,) = partial_api(cls).model_from_chunks(["{"])
        assert item.count is None and type(item) is cls
    prompt = schema_instruction(Editable)
    Editable.model_fields["count"].default = n
    Editable.model_rebuild(force=True)
    assert wire_schema(Editable)["properties"]["count"]["default"] == n
    assert prompt != schema_instruction(Editable) == schema_instruction(Editable.model_json_schema())
    assert next(partial_api(Editable).model_from_chunks(["{"])).count == n
    assert "count" in wire_schema(Child)["required"]
    assert Child(count=n, label=text).model_dump() == {"count": n, "label": text}


def test_python_extension_metadata_is_still_copied():
    def render(model: type[BaseModel]) -> dict[str, Any]:
        return {"metadata": {model.__name__}}

    wire_schema(Rows, render)["metadata"].clear()
    assert wire_schema(Rows, render)["metadata"] == {"Rows"}


def test_overridden_schema_builders_can_read_live_state():
    payload = {"title": "Before", "required": ["x"]}

    class Dynamic(BaseModel):
        @classmethod
        def model_json_schema(cls, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
            return payload

    assert "Before" in schema_instruction(Dynamic)
    wire_schema(Dynamic)["required"].clear()
    payload["title"] = "After"
    assert "After" in schema_instruction(Dynamic)
    assert wire_schema(Dynamic) == {"title": "After", "required": ["x"]}


@given(st.text(max_size=40), st.text(max_size=40))
def test_old_cache_codec_preserves_fields_named_like_core_schema_keywords(tag: str, alias: str) -> None:
    from instructor.v2.core import cache_response

    class Keywords(BaseModel):
        type: str = Field(alias="tag")
        validation_alias: str

    value = Keywords(tag=tag, validation_alias=alias)
    cache = AutoCache()
    store_cached_response(cache, "demo", value)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cache_response, "_SUPPORTS_BY_NAME", False)
        assert load_cached_response(cache, "demo", Keywords) == value


def test_schema_projections_do_not_retain_generated_classes():
    import gc
    import weakref

    source = create_model("Transient", value=(int, ...))
    wrapped = prepare_response_model(source)
    assert wrapped is not None
    live = weakref.ref(source), weakref.ref(wrapped)
    wire_schema(source)
    assert len(list(partial_api(source).model_from_chunks(['{"value":', "5}"]))) == 2
    OpenAIToolsHandler().prepare_request(wrapped, {"messages": []})
    del source, wrapped
    gc.collect()
    assert all(model() is None for model in live)


@given(st.dates())
def test_iterable_preserves_the_native_date_schema(day):
    from collections.abc import Iterable
    from datetime import date

    model: Any = prepare_response_model(Iterable[date])
    assert model.model_json_schema()["properties"]["tasks"]["items"]["format"] == "date"
    assert model.model_validate({"tasks": [day.isoformat()]}).tasks == [day]


@given(st.text(max_size=64), st.integers(), st.floats(allow_nan=False))
def test_scalar_subclasses_share_their_base_cache_encoding(text, number, fraction):
    for value in (text, number, fraction):
        wrapped = type("Scalar", (type(value),), {})(value)
        assert _canonical_cache_value(value) == _canonical_cache_value(wrapped)


@pytest.mark.parametrize("location", ["model", "field", "metadata"])
def test_nested_schema_callbacks_can_read_live_state(location):
    current = "Before"

    def amend(schema):
        schema["description"] = current

    class Live:
        def __get_pydantic_json_schema__(self, schema, handler):
            result = handler(schema)
            amend(result)
            return result

    class Nested(BaseModel):
        if location == "model":
            model_config = ConfigDict(json_schema_extra=amend)
        if location == "field":
            value: int = Field(json_schema_extra=amend)
        elif location == "metadata":
            value: Annotated[int, Live()]
        else:
            value: int

    class Envelope(BaseModel):
        nested: list[Nested]

    def description():
        schema = wire_schema(Envelope)["$defs"]["Nested"]
        if location != "model":
            schema = schema["properties"]["value"]
        assert schema["description"] in schema_instruction(Envelope)
        return schema["description"]

    assert description() == "Before"
    current = "After"
    assert description() == "After"


@given(st.integers(), st.lists(st.integers(), max_size=5))
def test_extension_keys_and_values_survive_the_schema_cache(key, values):
    def metadata(_model):
        return {"extra": {key: (values,)}}

    result = wire_schema(Rows, metadata)
    assert result["extra"] == {key: (values,)}
    result["extra"][key][0].append(7)
    assert wire_schema(Rows, metadata) == {"extra": {key: (values,)}}


@given(st.sampled_from(["model", "model-field", "typed-dict", "dataclass-field"]), st.text(max_size=20))
def test_preserve_business_defaults_during_field_name_conversion(kind: str, alias: str):
    """3d994be6, 3d6ff42b. A default value is data even when it resembles a schema."""
    from instructor.v2.core.cache_response import _field_name_schema

    default = {"type": kind, "validation_alias": alias}
    core = {"type": "default", "default": default, "schema": {"type": "dict"}}
    assert _field_name_schema(core, by_alias=False) == core


@given(st.text(alphabet="abc", max_size=18))
def test_named_alias_does_not_hide_a_live_schema(description: str) -> None:
    """dcf9b4fc. Generated provider schemas must honor each call's custom metadata."""
    from typing import Annotated

    from typing_extensions import TypeAliasType

    class Live:
        def __get_pydantic_json_schema__(self, schema, handler):
            return dict(handler(schema), description=description)

    Alias = TypeAliasType("Alias", Annotated[int, Live()])

    class Envelope(BaseModel):
        value: Alias

    before = wire_schema(Envelope)
    description += "!"
    assert wire_schema(Envelope) == Envelope.model_json_schema() != before
