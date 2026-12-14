"""OpenAI-specific schema helpers."""

from __future__ import annotations

import functools
from collections.abc import Callable
from copy import deepcopy
from typing import Literal, TypeVar

from pydantic import BaseModel

from instructor.v2.core.protocols import Model, Payload
from instructor.v2.core.utils import _unseen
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
    """Responses uses the class name and the same strict schema as structured text."""
    return {
        "type": "function",
        "name": model.__name__,
        "strict": True,
        "parameters": wire_schema(model, strict_json_schema),
        "description": model.__doc__ if model.__doc__ is not None else _description(model),
    }


def strict_json_schema(model: Model) -> Schema:
    return make_strict_schema(model.model_json_schema())


_Node = TypeVar("_Node", Schema, bool)


def _recursive(schema: Schema, ref: str) -> bool:
    """Follow local references by identity, including equivalent pointer spellings."""
    target = _local_ref(schema, ref)
    pending = [target]
    objects = (node for node in _unseen(pending) if isinstance(node, dict))
    for node in objects:
        pending.extend(value for _, value in schema_children(node))
        link = node.get("$ref")
        if not isinstance(link, str) or not link.startswith("#"):
            continue
        child = _local_ref(schema, link)
        if child is target:
            return True
        pending.append(child)
    return False


def _unwrap_ref(node: Schema) -> object:
    """Flatten single allOf wrappers and return the remaining reference, if any."""
    seen = {id(node)}
    while True:
        if node.get("default") is None:
            node.pop("default", None)
        match node.get("allOf"):
            case [dict() as inner] if id(inner) in seen:
                raise ValueError("Cyclic allOf object. Use a local $ref to express recursion.")
            case [dict() as inner]:
                seen.add(id(inner))
                del node["allOf"]
                node.update(inner | node)
            case _:
                return node.get("$ref")


def _expand(node: Schema, schema: Schema, outer: bool, recursive: Callable[[str], bool]) -> None:
    """Inline single wrappers and annotated references, keeping the nearest field metadata."""
    while isinstance(ref := _unwrap_ref(node), str) and len(node) > 1:
        target = _local_ref(schema, ref)
        # Recursive fields expose their shape once, at the document boundary.
        if isinstance(target, bool) or ((not outer or "$ref" in target) and recursive(ref)):
            return
        del node["$ref"]
        node.update(deepcopy(target) | node)
        outer = False


def _close_object(node: Schema) -> None:
    properties = node.get("properties")
    kind = node.get("type")
    match node.get("additionalProperties"):
        case None:
            mapping = kind == "object" and "properties" not in node
        case True:
            mapping = not properties
        case additional:
            mapping = isinstance(additional, dict)
    if mapping or node.get("patternProperties"):
        raise ValueError(
            "Arbitrary mapping schemas are not supported by OpenAI "
            "strict mode; use a model with named fields or pass strict=False"
        )
    types = kind if isinstance(kind, list) else (kind,)
    match properties:
        case dict():
            node.update(additionalProperties=False, required=list(properties))
        case _ if "object" in types:
            node["additionalProperties"] = False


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
