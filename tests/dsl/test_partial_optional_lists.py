from __future__ import annotations

import json
from typing import List, Optional, Union  # noqa: UP035

import pytest
from hypothesis import example, given, settings, strategies as st
from pydantic import BaseModel, Field, ValidationError, ValidationInfo, create_model, field_validator

from tests.coverage._streams import stream


class Item(BaseModel):
    name: str
    age: int

    @field_validator("name")
    @classmethod
    def uppercase_name(cls, value: str, info: ValidationInfo) -> str:
        return value.upper() if info.context and info.context.get("uppercase") else value


def envelope(items, default=None):
    return create_model("Envelope", items=(items, default), note=(str, ...))


NULLABLE = [envelope(Optional[List[Item]]), envelope(Optional[list[Item]]), envelope(list[Item] | None)]  # noqa: UP006
schemas = pytest.mark.parametrize("schema", [envelope(list[Item], ...), *NULLABLE])
pytestmark = pytest.mark.asyncio


@schemas
@settings(max_examples=25)
@given(st.text(min_size=1, max_size=24), st.integers(), st.booleans())
@example("Bo", 40, False)
async def test_nested_models_validate_as_their_collection_closes(schema, asynchronous, prefix, age, uppercase):
    """d99b6a36. Nullable lists must keep typed children, even across a split string."""
    context = {"uppercase": uppercase}
    chunks = [
        '{"items":[{"name":"Alice","age":30},',
        '{"name":' + json.dumps(prefix)[:-1],
        'b","age":' + str(age) + "}]",
        ',"note":"d',
        'one"}',
    ]
    first, opened, filled, closed, final = [m async for m in stream(schema, chunks, asynchronous, context=context)]
    assert first.items[0].age == 30 and first.note is None
    item = opened.items[1]
    assert isinstance(item, Item) and item.name == prefix and item.age is None
    assert filled.items[1].age == age and filled.note is None
    assert closed.note == "d" and closed.items == final.items
    assert [v.name for v in closed.items] == [s.upper() if uppercase else s for s in ("Alice", prefix + "b")]
    assert final == schema.model_validate_json("".join(chunks), context=context)


@pytest.mark.parametrize("schema", [*NULLABLE, envelope(list[Item] | None, Field(default_factory=list))])
async def test_null_empty_and_missing_remain_distinct(schema, asynchronous):
    default = [] if schema.model_fields["items"].default_factory else None
    for start, expected in [('{"items":null,', None), ('{"items":[],', []), ("{", default)]:
        assert [m.items async for m in stream(schema, [start, '"note":"done"}'], asynchronous)] == [expected] * 2


@schemas
async def test_invalid_child_and_missing_final_field_fail_at_their_boundary(schema, asynchronous):
    for text, missing in [
        ('{"items":[{"name":"Alice"}],"note":"d', "age"),
        ('{"items":[{"name":"Alice","age":30}]}', "note"),
    ]:
        with pytest.raises(ValidationError, match=missing):
            await anext(stream(schema, [text], asynchronous))


async def test_optional_items_and_ambiguous_collections(asynchronous):
    chunks = ['{"items":[null,{"name":"Alice","age":30}],', '"note":"done"}']
    schema = envelope(Optional[list[Optional[Item]]])
    outputs = [m.items async for m in stream(schema, chunks, asynchronous)]
    assert outputs == [[None, Item(name="Alice", age=30)]] * 2

    class OtherItem(BaseModel):
        label: str

    schema = envelope(Union[list[Item], list[OtherItem], None])
    chunks = ['{"items":[{"label":"other"}],', '"note":"done"}']
    early, final = [m.items async for m in stream(schema, chunks, asynchronous)]
    assert early == [{"label": "other"}] and final == [OtherItem(label="other")]
