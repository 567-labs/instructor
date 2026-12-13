"""Offline contracts for OpenAI strict schemas and provider batch envelopes."""

from __future__ import annotations

import io
import json
from copy import deepcopy
from typing import Annotated, Any

import pytest
from hypothesis import given, strategies as st
from openai.lib._pydantic import to_strict_json_schema
from pydantic import BaseModel, Field

from instructor.batch import BatchRequest
from instructor.v2.providers.openai.schema import make_strict_schema

pytestmark = pytest.mark.unit


class Child(BaseModel):
    label: str = Field(default="child", description="Child label")
    tags: list[str] = Field(default_factory=list)


class Alternative(BaseModel):
    count: int = 0


class Document(BaseModel):
    title: str = Field(default="untitled", description="Document title", alias="documentLabel")
    child: Child | None = None
    described: Child = Field(description="Described child", title="Child field")
    entries: list[Child | Alternative] = Field(default_factory=list)


def shared(source: dict[str, Any]) -> type[BaseModel]:
    class Model(BaseModel):
        @classmethod
        def model_json_schema(cls, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
            return source

    return Model


def request(model: type[BaseModel]) -> BatchRequest:
    return BatchRequest(
        custom_id="row", messages=[{"role": "user", "content": "Extract"}], response_model=model, model="local"
    )


def strict(model: type[BaseModel]) -> dict[str, Any]:
    original = deepcopy(model.model_json_schema())
    result = request(model).to_openai_format()["body"]["response_format"]["json_schema"]["schema"]
    assert model.model_json_schema() == original
    assert make_strict_schema(json.loads(json.dumps(result))) == result
    return result


def test_batch_schema_and_saved_envelope_match_sdk():
    row = request(Document)
    output = io.BytesIO()
    row.save_to_file(output, "openai")
    data = json.loads(output.getvalue())
    assert data == row.to_openai_format()
    schema = strict(Document)
    from instructor.v2.providers.openai.schema import responses_tool

    assert schema == responses_tool(Document)["parameters"] == to_strict_json_schema(Document)
    assert schema["required"] == ["documentLabel", "child", "described", "entries"]
    assert schema["$defs"]["Child"]["required"] == ["label", "tags"]
    assert schema["$defs"]["Alternative"]["required"] == ["count"]
    fields = schema["properties"]
    assert fields["child"]["anyOf"][1] == {"type": "null"}
    assert (fields["documentLabel"]["description"], fields["documentLabel"]["default"]) == (
        "Document title",
        "untitled",
    )
    assert fields["described"] == dict(schema["$defs"]["Child"], description="Described child", title="Child field")


class Left(BaseModel):
    children: list[Annotated[Right, Field(description="Right child")]] = Field(default_factory=list)


class Right(BaseModel):
    children: list[Annotated[Left, Field(description="Left child")]] = Field(default_factory=list)


def test_recursive_references_retain_their_descriptions():
    class Node(BaseModel):
        next: Node = Field(description="Next node")
        children: list[Annotated[Node, Field(description="Nested node")]] = Field(default_factory=list)

    node = strict(Node)
    assert "$ref" not in node
    child = node["properties"]["next"]
    assert child["type"] == "object" and child["description"] == "Next node"
    assert child["properties"]["next"] == {"$ref": "#/$defs/Node", "description": "Next node"}
    assert "Nested node" in json.dumps(node)
    Left.model_rebuild()
    tree = strict(Left)
    for key, target in (("Left", "Right"), ("Right", "Left")):
        definition = tree["$defs"][key]
        assert definition["required"] == ["children"] and not definition["additionalProperties"]
        assert definition["properties"]["children"]["items"] == {
            "$ref": f"#/$defs/{target}",
            "description": f"{target} child",
        }


@given(st.lists(st.lists(st.integers(0, 4), min_size=1, max_size=3), min_size=1, max_size=5))
def test_annotated_reference_graphs_are_stable_after_json_round_trip(edges):
    """93a913ec. Cycles through schema siblings must remain finite under repeated conversion."""

    def member(index):
        return {"$ref": f"#/$defs/{index % len(edges)}", "description": "Child"}

    definitions = {
        str(i): {"type": "object", "properties": {str(k): member(v) for k, v in enumerate(links)}}
        for i, links in enumerate(edges)
    }
    schema = strict(shared({"$defs": definitions, "$ref": "#/$defs/0"}))

    def check(node):
        if "properties" in node:
            assert node["required"] == list(node["properties"])
            assert node["additionalProperties"] is False
        if "$ref" in node:
            assert node["$ref"].removeprefix("#/$defs/") in definitions
        return node

    json.loads(json.dumps(schema), object_hook=check)


@pytest.mark.parametrize("keyword", ["anyOf", "oneOf", "allOf"])
@pytest.mark.parametrize("defs", ["$defs", "definitions"])
def test_schema_positions_are_strict_without_changing_data_or_boolean_constraints(keyword, defs):
    obj = {
        "type": ["object", "null"],
        "title": "Nested",
        "description": "Inner",
        "examples": [{"value": 7}],
        "properties": {"value": {"type": "integer", "default": 7}},
    }
    normalized = dict(obj, required=["value"], additionalProperties=False)

    def source(inner):
        return {
            "type": "object",
            "additionalProperties": True,
            defs: {"Nested": inner},
            "examples": [{"type": "object", "additionalProperties": True}],
            "properties": {
                "forbidden": False,
                "allowed": True,
                "nullable": inner,
                "choice": {keyword: [inner, {"type": "null"}]},
                "array": {"type": "array", "items": inner},
                "tuple": {"type": "array", "prefixItems": [inner, False], "items": False, "minItems": 2, "maxItems": 2},
            },
        }

    model = shared(source(obj))
    result = strict(model)
    assert result == dict(source(normalized), required=list(result["properties"]), additionalProperties=False)
    result["properties"]["array"]["items"]["title"] = "Changed"
    assert strict(model)["properties"]["array"]["items"]["title"] == "Nested"


class Inventory(BaseModel):
    counts: dict[str, int]


class Warehouse(BaseModel):
    items: list[Inventory]


class Metadata(BaseModel):
    values: dict[str, Any]


pattern = {"type": "object", "patternProperties": {"^label": {"type": "string"}}}


@pytest.mark.parametrize(
    "model",
    [
        Inventory,
        Warehouse,
        Metadata,
        shared(
            {"type": "object", "properties": {"known": {"type": "string"}}, "additionalProperties": {"type": "integer"}}
        ),
        shared({"type": "object", "properties": {"choice": {"anyOf": [{"type": "null"}, pattern]}}}),
    ],
    ids=["typed", "nested", "untyped", "additional-properties", "pattern-properties"],
)
def test_open_mappings_require_non_strict_openai_or_anthropic(model):
    row = request(model)
    original = deepcopy(model.model_json_schema())
    with pytest.raises(ValueError, match="mapping.*OpenAI.*strict"):
        row.to_openai_format()
    tool = row.to_anthropic_format()["params"]["tools"][0]
    assert tool["input_schema"] == {"additionalProperties": False, **original}
    spec = row.model_copy(update={"strict": False}).to_openai_format()["body"]["response_format"]["json_schema"]
    assert spec["strict"] is False and spec["schema"] == model.model_json_schema() == original


@given(st.text(max_size=64))
def test_ref_wrappers_preserve_the_nearest_description(text):
    """a9767e23. Single allOf aliases resolve exactly as inline references do."""
    definitions = {"Child": Child.model_json_schema()}
    member = {"allOf": [{"$ref": "#/$defs/Child"}], "description": text}
    schema = {"type": "object", "properties": {"child": member}, "$defs": definitions}
    inline = strict(shared(schema))
    assert inline == to_strict_json_schema(shared(deepcopy(schema)))
    definitions["Alias"] = {"$ref": "#/$defs/Child", "description": "Other"}
    member["allOf"] = [{"$ref": "#/$defs/Alias"}]
    assert strict(shared(schema))["properties"] == inline["properties"]


def test_boolean_references_and_cyclic_aliases_survive_rewriting():
    source = {
        "$defs": {
            "a": {"$ref": "#/$defs/b"},
            "b": {"$ref": "#/$defs/a"},
            "flag": False,
            "via": {"$ref": "#/$defs/flag"},
        },
        "type": "object",
        "properties": {
            "loop": {"$ref": "#/$defs/a", "description": "Unproductive cycle"},
            "absent": {"$ref": "#/$defs/flag", "default": None},
            "indirect": {"$ref": "#/$defs/via", "description": "Never"},
            "empty": {"type": ["object", "null"], "additionalProperties": False},
        },
    }
    fields = strict(shared(source))["properties"]
    assert fields["loop"] == source["properties"]["loop"]
    assert fields["absent"] == {"$ref": "#/$defs/flag"}
    assert fields["indirect"] == {"$ref": "#/$defs/flag", "description": "Never"}
    assert fields["empty"] == source["properties"]["empty"]


@given(st.integers(1, 20), st.integers(0, 20))
def test_cyclic_python_wrappers_fail_without_mutating_the_original(size, back):
    nodes: list[dict[str, Any]] = [{"title": str(i)} for i in range(size)]
    target = nodes[back % size]
    for node, child in zip(nodes, nodes[1:] + [target], strict=True):
        node["allOf"] = [child]
    with pytest.raises(ValueError, match=r"Cyclic allOf.*local"):
        make_strict_schema(nodes[0])
    assert nodes[-1]["allOf"][0] is target
    nodes[-1].pop("allOf")
    assert make_strict_schema(nodes[0]) == {"title": "0"}
