"""Schemas can be edited by SDKs and hooks without affecting later requests."""

from copy import deepcopy
from functools import reduce
from operator import getitem
from typing import Annotated, Any

import pytest
from hypothesis import example, given, settings, strategies as st
from pydantic import BaseModel, ConfigDict, Field, create_model

from instructor.cache import AutoCache, _canonical_cache_value, load_cached_response, store_cached_response
from instructor.v2.core.response_model import prepare_response_model
from instructor.v2.core.wire_schema import schema_instruction, wire_schema
from instructor.v2.providers.anthropic.handlers import AnthropicToolsHandler
from instructor.v2.providers.mistral.handlers import MistralToolsHandler
from instructor.v2.providers.openai.handlers import OpenAIResponsesToolsHandler, OpenAIToolsHandler
from tests.coverage._streams import partial_api
from tests.v2._answers import Value


class Rows(BaseModel):
    rows: list[Value]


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
    schema["$defs"]["Value"]["properties"]["value"]["description"] = injected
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
        assert (item.count, type(item)) == (None, cls)
    prompt = schema_instruction(Editable)
    Editable.model_fields["count"].default = n
    Editable.model_rebuild(force=True)
    assert wire_schema(Editable)["properties"]["count"]["default"] == n
    assert prompt != schema_instruction(Editable) == schema_instruction(Editable.model_json_schema())
    assert next(partial_api(Editable).model_from_chunks(["{"])).count == n
    assert "count" in wire_schema(Child)["required"]
    assert Child(count=n, label=text).model_dump() == {"count": n, "label": text}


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


@pytest.mark.parametrize("location", ["model", "field", "metadata", "alias"])
@given(before=st.text(alphabet="abc", max_size=18))
@example(before="Before")
def test_nested_schema_callbacks_can_read_live_state(location, before):
    """dcf9b4fc. Generated schemas must honor live metadata, even on a named alias."""
    from typing_extensions import TypeAliasType

    def amend(schema):
        schema["description"] = current

    class Live:
        def __get_pydantic_json_schema__(self, schema, handler):
            result = handler.resolve_ref_schema(handler(schema))
            amend(result)
            return result

    if location == "alias":
        Alias = TypeAliasType("Alias", Annotated[int, Live()])
        Envelope = create_model("Envelope", value=(Alias, ...))
    else:
        metadata = {"field": Field(json_schema_extra=amend), "metadata": Live(), "model": Field()}

        class Nested(BaseModel):
            model_config = ConfigDict(json_schema_extra=amend if location == "model" else None)
            value: Annotated[int, metadata[location]]

        Envelope = create_model("Envelope", nested=(list[Nested], ...))

    path = {"alias": ("Alias",), "model": ("Nested",)}.get(location, ("Nested", "properties", "value"))
    for current in (before, before + "!"):
        schema = wire_schema(Envelope)
        assert schema == Envelope.model_json_schema()
        assert reduce(getitem, path, schema["$defs"])["description"] == current
        assert current in schema_instruction(Envelope)


@given(st.integers(), st.lists(st.integers(), max_size=5), st.sampled_from((list, set)))
def test_extension_keys_and_values_survive_the_schema_cache(key, values, container):
    """A tuple changes type in JSON and a set cannot be encoded. Both require a fresh copy."""

    def metadata(model):
        return {"extra": {key: (values,)}, "metadata": container([model.__name__])}

    result = wire_schema(Rows, metadata)
    assert result["extra"] == {key: (values,)}
    assert result["extra"][key][0] is not values
    result["metadata"].clear()
    result["extra"][key][0].append(7)
    assert wire_schema(Rows, metadata) == metadata(Rows)


@given(st.sampled_from(["model", "model-field", "typed-dict", "dataclass-field"]), st.text(max_size=20))
def test_preserve_business_defaults_during_field_name_conversion(kind: str, alias: str):
    """3d994be6, 3d6ff42b. A default value is data even when it resembles a schema."""
    from instructor.v2.core.cache_response import _field_name_schema

    default = {"type": kind, "validation_alias": alias}
    core = {"type": "default", "default": default, "schema": {"type": "dict"}}
    assert _field_name_schema(core, by_alias=False) == core
