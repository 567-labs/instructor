"""Compile wire schemas once, then give every request its own JSON tree."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from copy import deepcopy
from functools import lru_cache, partial
from typing import Any, TypeVar
from urllib.parse import unquote

from jiter import from_json
from pydantic import BaseModel

from instructor.v2.core.protocols import Model
from instructor.v2.core.utils import _per_revision, is_model, type_nodes

T = TypeVar("T")
Schema = dict[str, Any]
Render = Callable[[Model], Schema]
_Encoder = Callable[[Render], bytes | Schema]


_STANDARD = BaseModel.model_json_schema.__func__
_DEFAULT_HOOK = BaseModel.__get_pydantic_json_schema__.__func__


def _has_live_schema(root: Model) -> bool:
    """Check nested models and Annotated metadata once per compiled validator."""
    for node in type_nodes(root, metadata=True):
        hook = getattr(node, "__get_pydantic_json_schema__", None)
        if hook is not None and getattr(hook, "__func__", None) is not _DEFAULT_HOOK:
            return True
        if callable(getattr(node, "json_schema_extra", None)):
            return True
        if is_model(node) and callable(node.model_config.get("json_schema_extra")):
            return True
    return False


def _plain(model: Model) -> Schema:
    return model.model_json_schema()


def _encode(model: Model, render: Render) -> bytes | Schema:
    schema = render(model)
    try:
        data = json.dumps(schema, ensure_ascii=False, separators=(",", ":")).encode()
        if from_json(data) == schema:
            return data
    except (TypeError, ValueError):
        pass
    # Non-JSON metadata, including tuples and integer keys, must survive unchanged.
    return deepcopy(schema)


def _wire_cache(model: Model) -> _Encoder | None:
    try:
        if not _has_live_schema(model):
            return lru_cache(maxsize=16)(partial(_encode, model))
    except NameError:
        pass  # A local record may need Pydantic's private namespace.
    return None


def _encoder(model: Model) -> _Encoder | None:
    if getattr(model.model_json_schema, "__func__", None) is _STANDARD:
        return _per_revision(model, _wire_cache)
    return None


def wire_schema(model: Model, render: Render = _plain) -> Schema:
    """Custom builders and nested schema callbacks may depend on live state."""
    if (encode := _encoder(model)) is None:
        return deepcopy(render(model))
    snapshot = encode(render)
    return from_json(snapshot) if isinstance(snapshot, bytes) else deepcopy(snapshot)


def _derived_schema(model: Model, build: Callable[[Model], T]) -> T:
    """Private read-only results. Bypass caching for dynamic schema hooks."""
    return build(model) if _encoder(model) is None else _per_revision(model, build)


def _instruction(source: Schema | Model) -> str:
    schema = source.model_json_schema() if isinstance(source, type) else source
    data = json.dumps(schema, ensure_ascii=False, indent=2)
    return f"Return the parsed objects in json. Output an instance matching this json_schema.\n{data}"


def schema_instruction(schema: Schema | Model) -> str:
    """Reuse an immutable Unicode prompt until the model is rebuilt."""
    return _derived_schema(schema, _instruction) if isinstance(schema, type) else _instruction(schema)


_MAPS = {"$defs", "definitions", "dependentSchemas", "patternProperties", "properties"}
_SUBSCHEMAS = frozenset(
    "allOf anyOf oneOf prefixItems additionalItems additionalProperties contains contentSchema "
    "else if items not propertyNames then unevaluatedItems unevaluatedProperties".split()
)


def _local_ref(schema: Schema, ref: str) -> Schema | bool:
    """Resolve a JSON Pointer in the original document, without fetching a resource."""
    if ref == "#":
        return schema
    if not ref.startswith("#/"):
        raise ValueError(f"Unexpected $ref format {ref!r}. Only local JSON Schema references are supported")
    node: Any = schema
    for part in unquote(ref[2:]).split("/"):
        if isinstance(node, list):
            index = int(part)
            if index < 0 or str(index) != part:
                raise ValueError(f"Invalid JSON Pointer index {part!r}")
            node = node[index]
        else:
            node = node[part.replace("~1", "/").replace("~0", "~")]
    if not isinstance(node, (dict, bool)):
        raise ValueError(f"JSON Pointer {ref!r} must target a schema object or boolean")
    return node


def schema_children(schema: Schema) -> Iterator[tuple[str, Schema]]:
    """Visit schema positions only. Property names, examples and defaults are data."""
    for key, value in schema.items():
        if key in _MAPS and isinstance(value, dict):
            for name, child in value.items():
                if isinstance(child, dict):
                    yield f"{key}.{name}", child
        elif key in _SUBSCHEMAS:
            if isinstance(value, dict):
                yield key, value
            elif isinstance(value, list):
                for index, child in enumerate(value):
                    if isinstance(child, dict):
                        yield f"{key}[{index}]", child


def _title(model: Model) -> str:
    return model.model_json_schema().get("title", model.__name__)


def schema_title(model: Model) -> str:
    return _derived_schema(model, _title)


def default_description(model: Model) -> str:
    return f"Correctly extracted `{model.__name__}` with all the required parameters with correct types"


def tool_metadata(model: Model, schema: Schema, parameters: Schema | None = None) -> Schema:
    """Use the native schema for naming. Document OpenAI parameters on a private copy."""
    short = None
    if model.__doc__ and (parameters is not None or "description" not in schema):
        from docstring_parser import parse

        doc = parse(model.__doc__)
        short = doc.short_description
        if parameters is not None and "properties" in parameters:
            properties = parameters["properties"] = parameters["properties"].copy()
            for param in doc.params:
                prop = properties.get(param.arg_name)
                if isinstance(prop, dict) and "description" not in prop and param.description:
                    properties[param.arg_name] = dict(prop, description=param.description)
    return {
        "name": schema.get("title", model.__name__),
        "description": schema.get("description", short or default_description(model)),
    }
