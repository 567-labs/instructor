"""OpenAI-specific schema helpers."""

from __future__ import annotations

import functools
from collections.abc import Callable
from copy import deepcopy
from typing import Literal, TypeVar

from pydantic import BaseModel

from instructor.v2.core.protocols import Model, Payload
from instructor.v2.core.wire_schema import Schema, _local_ref, schema_children, tool_metadata, wire_schema
from instructor.v2.core.wire_schema import default_description as _description


@functools.lru_cache(maxsize=256)
def generate_openai_schema(model: Model) -> Schema:
    """Build a function declaration with Pydantic's required set and documented field descriptions."""
    schema = model.model_json_schema()
    params = {key: value for key, value in schema.items() if key not in ("title", "description")}
    # Default factories leave no JSON default but still make the field optional.
    params["required"] = sorted(schema.get("required", []))
    return {**tool_metadata(model, schema, params), "parameters": params}


def _strict_tool(model: Model) -> Schema:
    function = generate_openai_schema.__wrapped__(model)
    function["strict"] = True
    function["parameters"] = make_strict_schema(function["parameters"])
    return function


def function_tool(model: Model, strict: bool = False) -> Schema:
    build = _strict_tool if strict else generate_openai_schema.__wrapped__
    return {"type": "function", "function": wire_schema(model, build)}


def set_chat_tools(
    request: Payload, models: tuple[Model, ...], default: Literal["any", "auto"] | None = None, strict: bool = False
) -> None:
    """Force the declared tool name only if neither the caller nor the adapter selected a policy."""
    tools = request["tools"] = [function_tool(model, strict) for model in models]
    if "tool_choice" not in request:
        request["tool_choice"] = default or {"type": "function", "function": {"name": tools[0]["function"]["name"]}}


def responses_tool(model: Model) -> Schema:
    from openai import pydantic_function_tool

    function = pydantic_function_tool(model)["function"]
    return {
        "type": "function",
        "name": function["name"],
        "strict": True,
        "parameters": function.get("parameters", {}),
        "description": function.get("description", _description(model)),
    }


def strict_json_schema(model: Model) -> Schema:
    return make_strict_schema(model.model_json_schema())


_Node = TypeVar("_Node", Schema, bool)


def _recursive(schema: Schema, ref: str) -> bool:
    """Follow local references by identity, including equivalent pointer spellings."""
    target = _local_ref(schema, ref)
    pending = [target]
    seen = set()
    while pending:
        node = pending.pop()
        if isinstance(node, bool) or id(node) in seen:
            continue
        seen.add(id(node))
        link = node.get("$ref")
        if isinstance(link, str) and link.startswith("#"):
            child = _local_ref(schema, link)
            if child is target:
                return True
            pending.append(child)
        pending.extend(value for _, value in schema_children(node))
    return False


def _unwrap(node: Schema) -> None:
    seen = {id(node)}
    while True:
        if node.get("default") is None:
            node.pop("default", None)
        parts = node.get("allOf")
        if not isinstance(parts, list) or len(parts) != 1 or not isinstance(inner := parts[0], dict):
            return
        if id(inner) in seen:
            raise ValueError("Cyclic allOf object. Use a local $ref to express recursion.")
        seen.add(id(inner))
        del node["allOf"]
        node.update(inner | node)


def _expand(node: Schema, schema: Schema, outer: bool, recursive: Callable[[str], bool]) -> None:
    """Inline single wrappers and annotated references, keeping the nearest field metadata."""
    while True:
        _unwrap(node)
        ref = node.get("$ref")
        if not isinstance(ref, str) or len(node) == 1:
            return
        target = _local_ref(schema, ref)
        # Recursive fields expose their shape once, at the document boundary.
        if isinstance(target, bool) or ((not outer or "$ref" in target) and recursive(ref)):
            return
        del node["$ref"]
        node.update(deepcopy(target) | node)
        outer = False


def _close_object(node: Schema) -> None:
    properties = node.get("properties")
    additional = node.get("additionalProperties")
    kind = node.get("type")
    if (
        isinstance(additional, dict)
        or (additional is True and not properties)
        or (kind == "object" and "properties" not in node and additional is None)
        or node.get("patternProperties")
    ):
        raise ValueError(
            "Arbitrary mapping schemas are not supported by OpenAI "
            "strict mode; use a model with named fields or pass strict=False"
        )
    if kind == "object" or (isinstance(kind, list) and "object" in kind) or isinstance(properties, dict):
        node["additionalProperties"] = False
    if isinstance(properties, dict):
        node["required"] = list(properties)


def make_strict_schema(schema: _Node) -> _Node:
    """Close objects and require their declared fields on a private copy."""
    if isinstance(schema, bool):
        return schema
    recursive = functools.cache(functools.partial(_recursive, schema))
    strict_schema = deepcopy(schema)
    nodes: list[tuple[Schema, bool]] = [(strict_schema, True)]
    visited = set()
    while nodes:
        node, outer = nodes.pop()
        if id(node) in visited:
            continue
        visited.add(id(node))
        _expand(node, schema, outer, recursive)
        _close_object(node)
        outer = node is strict_schema
        nodes.extend((child, outer and path.startswith("properties.")) for path, child in schema_children(node))
    return strict_schema


_Model = TypeVar("_Model", bound=BaseModel)


def prepare_gateway_schema(response_model: type[_Model], new_kwargs: Payload) -> tuple[type[_Model], Payload]:
    """Writer and Perplexity accept a schema without an OpenAI format name."""
    new_kwargs["response_format"] = {"type": "json_schema", "json_schema": {"schema": wire_schema(response_model)}}
    return response_model, new_kwargs
