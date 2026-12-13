"""Google schema conversion runs locally, without credentials or model calls."""

from copy import deepcopy
from decimal import Decimal
from enum import Enum
from urllib.parse import quote

import pytest
from hypothesis import example, given, strategies as st
from pydantic import BaseModel

from instructor.v2.core.errors import ConfigurationError
from instructor.v2.providers.gemini.utils import map_to_gemini_function_schema as convert
from instructor.v2.providers.openai.schema import make_strict_schema


class Priority(Enum):
    LOW = "low"
    HIGH = "high"


class Task(BaseModel):
    priority: Priority
    ready: bool
    description: str | None = None
    count: int | None = None


class Order(BaseModel):
    tasks: list[Task]
    price: Decimal
    current: Task | None = None


def test_nested_enums_defaults_and_decimal_are_projected_without_changing_the_schema():
    schema = Order.model_json_schema()
    original = deepcopy(schema)
    result = convert(schema)
    assert schema == original and "$defs" in schema and "$defs" not in result
    assert result["required"] == ["tasks", "price"]
    assert [a["type"] for a in result["properties"]["price"]["anyOf"]] == ["number", "string"]
    assert result["properties"]["current"] == {**result["properties"]["tasks"]["items"], "nullable": True}
    assert result["properties"]["tasks"] == {
        "type": "array",
        "items": {
            "type": "object",
            "required": ["priority", "ready"],
            "properties": {
                "priority": {"type": "string", "format": "enum", "enum": ["low", "high"]},
                "ready": {"type": "boolean"},
                "description": {"type": "string", "nullable": True},
                "count": {"type": "integer", "nullable": True},
            },
        },
    }


@given(st.integers(-1000, 1000), st.integers(1, 100))
def test_google_tool_schema_preserves_numeric_and_array_constraints(start, width):
    from instructor.v2.providers.genai.utils import map_to_genai_schema

    high = start + width
    item = {"type": "integer", "enum": [start, high], "minimum": start, "maximum": high}
    schema = {"type": "array", "minItems": 1, "maxItems": width, "items": item}
    parameters = map_to_genai_schema(schema)
    assert (parameters.min_items, parameters.max_items) == (1, width)
    assert parameters.items is not None
    assert (parameters.items.minimum, parameters.items.maximum) == (start, high)
    assert parameters.items.enum == [str(start), str(high)] and item["enum"] == [start, high]
    assert convert({"type": "string", "const": str(start)})["enum"] == [str(start)]
    assert convert({"type": "integer", "const": start, "description": None}) == {
        "type": "integer",
        "enum": [str(start)],
        "format": "enum",
    }


@given(
    choices=st.lists(st.sampled_from(["string", "integer", "number", "boolean", "null"]), unique=True, min_size=2),
    name=st.text(max_size=20),
)
@example(choices=["integer", "string"], name="value")
def test_1964_union_order_is_preserved_and_only_a_nullable_pair_collapses(choices, name):
    """16dfad72. Schema inspection must never print private property names or values."""
    from contextlib import redirect_stdout
    from io import StringIO

    variants = [{"type": kind} for kind in choices]
    schema = {"type": "object", "properties": {name: {"anyOf": variants}}}
    with redirect_stdout(StringIO()) as output:
        field = convert(schema)["properties"][name]
    assert output.getvalue() == ""
    if "null" in choices and len(choices) == 2:
        assert field == {"type": next(t for t in choices if t != "null"), "nullable": True}
    else:
        assert field == {"anyOf": variants}


@pytest.mark.parametrize("project", [convert, make_strict_schema], ids=["google", "openai"])
@given(st.text(max_size=32), st.integers(0, 4))
@example("a~1/%20", 0)
def test_local_references_keep_array_positions_overrides_and_literal_examples(project, label, index):
    token = quote(label.replace("~", "~0").replace("/", "~1"))
    ref = {"$ref": f"#/$defs/{token}/anyOf/{index}"}
    target = {"type": "string", "description": "fallback"}
    schema = {
        "$defs": {label: {"anyOf": [{"type": "number"}] * index + [target]}},
        "properties": {"unit": dict(ref, description=label)},
        "example": ref,
    }
    original = deepcopy(schema)
    result = project(schema)
    assert result["properties"]["unit"] == {"type": "string", "description": label}
    assert result["example"] == ref and schema == original


@pytest.mark.parametrize("token", ["-1", "00", "+0", "-", "2", "1"])
def test_google_rejects_invalid_indices_and_non_object_targets(token):
    with pytest.raises(ConfigurationError, match="Unresolvable"):
        convert({"$defs": {"variants": [{}, False]}, "items": {"$ref": f"#/$defs/variants/{token}"}})


def test_recursive_references_cannot_expand_to_finite_tool_parameters():
    with pytest.raises(ConfigurationError, match="ecursive"):
        convert({"properties": {"self": {"$ref": "#"}}})


def test_small_doubling_graph_has_bounded_expansion():
    definitions = {"0": {"type": "string"}}
    for depth in range(1, 16):
        ref = {"$ref": f"#/$defs/{depth - 1}"}
        definitions[str(depth)] = {"properties": {"left": ref.copy(), "right": ref.copy()}}
    with pytest.raises(ConfigurationError, match="expansion limit"):
        convert({"$ref": "#/$defs/15", "$defs": definitions})
