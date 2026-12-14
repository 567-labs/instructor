"""Serialize and restore cached runtime responses."""

from __future__ import annotations

import inspect
import json
import logging
from collections import deque
from collections.abc import Callable
from contextlib import suppress
from dataclasses import is_dataclass
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, TypeVar, get_args

from pydantic import BaseModel, ValidationError
from pydantic_core import SchemaValidator

from instructor.v2.core.hooks import Hooks, _capture_raw
from instructor.v2.core.utils import _SCHEMA_DATA, _map_result, _per_revision, reject_async_validators

if TYPE_CHECKING:
    from instructor.cache import BaseCache
    from instructor.v2.core.protocols import Context, Model, Payload
    from instructor.v2.core.providers import Mode, Provider

    _Call = tuple[Model | None, Provider, Mode, Context, Any, tuple[Any, ...], Payload, bool]

logger = logging.getLogger("instructor.cache")
M = TypeVar("M", bound=BaseModel)
_FORMAT = "field-names-v2"
_SUPPORTS_BY_NAME = "by_name" in inspect.signature(BaseModel.model_validate_json).parameters


def _field_name_schema(node: Any, *, by_alias: bool) -> Any:
    """Enable field names on nested schemas without changing the caller's model."""
    if isinstance(node, list):
        return [_field_name_schema(item, by_alias=by_alias) for item in node]
    if not isinstance(node, dict):
        return node
    kind = node.get("type")
    # Maps can include fields named "type", "metadata" or "validation_alias".
    opaque = _SCHEMA_DATA if isinstance(kind, str) else ()
    result = {k: v if k in opaque else _field_name_schema(v, by_alias=by_alias) for k, v in node.items()}
    match kind:
        case "model-field" | "typed-dict-field" | "dataclass-field" if not by_alias:
            result.pop("validation_alias", None)
        case "model" | "typed-dict" | "dataclass":
            result["config"] = dict(
                node.get("config", {}), populate_by_name=True, validate_by_name=True, validate_by_alias=by_alias
            )
    return result


def _legacy_validator(model: type[BaseModel], *, by_alias: bool) -> SchemaValidator:
    # A patched schema must not reuse the original model's compiled validator.
    options: dict[str, Any] = (
        {"_use_prebuilt": False} if "_use_prebuilt" in inspect.signature(SchemaValidator).parameters else {}
    )
    return SchemaValidator(_field_name_schema(model.__pydantic_core_schema__, by_alias=by_alias), **options)


_LEGACY = {alias: partial(_legacy_validator, by_alias=alias) for alias in (False, True)}


def load_cached_response(
    cache: BaseCache,
    key: str,
    response_model: type[M],
    *,
    context: dict[str, Any] | None = None,
    strict: bool | None = None,
) -> M | None:
    """Return parsed model if *key* exists in *cache* else None."""
    reject_async_validators(response_model)
    cached = cache.get(key)
    if cached is None:
        return None

    def validate(value: str, by_alias: bool = True) -> M:
        if _SUPPORTS_BY_NAME:
            return response_model.model_validate_json(
                value, by_alias=by_alias, by_name=True, context=context, strict=strict
            )
        # Older Pydantic versions require a field-name validator built from the schema.
        validator = _per_revision(response_model, _LEGACY[by_alias])
        return validator.validate_json(value, context=context, strict=strict)

    logger.debug("cache hit: %s", key)
    model, raw = _unpack(response_model, validate, cached)
    if raw is None:
        return model
    value = _decode(raw, fallback=raw)
    if isinstance(value, dict) and value.keys() & {"id", "object", "model", "choices"}:
        value = json.loads(raw, object_hook=lambda fields: SimpleNamespace(**fields))
    object.__setattr__(model, "_raw_response", value)
    return model


def _unpack(model: type[M], validate: Callable[..., M], cached: str) -> tuple[M, str | None]:
    """Only unwrap exact envelopes. Extra fields belong to the caller's model."""
    data = _decode(cached)
    if isinstance(data, dict) and isinstance(data.get("model"), str) and isinstance(data.get("raw"), str | None):
        inner, raw = data.pop("model"), data.pop("raw", None)
        if data == {"$instructor_cache": _FORMAT}:
            return validate(inner, False), raw
        if not data:
            return _untagged(model, validate, cached, inner, raw)
    return validate(cached), None


def _untagged(
    model: type[M], validate: Callable[..., M], cached: str, inner: str, raw: str | None
) -> tuple[M, str | None]:
    """Legacy entries used aliases, Python names, or business fields called model and raw."""
    aliases = (True,)
    match _decode(inner):
        case dict() as fields if fields.keys() == model.model_fields.keys():
            aliases = (False, True)
    for alias in aliases:
        try:
            return validate(inner, alias), raw
        except ValidationError as exc:
            invalid = exc
        if {e["type"] for e in invalid.errors(include_input=False)} - {"json_invalid", "model_type", "missing"}:
            raise invalid
    with suppress(ValidationError):
        return validate(cached), None
    raise invalid from None


def _decode(value: Any, fallback: Any = None) -> Any:
    try:
        return json.loads(value)
    except (TypeError, ValueError, RecursionError):
        return fallback


def _dump_raw(raw: Any) -> str | None:
    if raw is None:
        return None
    with suppress(AttributeError, TypeError):
        return raw.model_dump_json()
    with suppress(TypeError, ValueError):
        return json.dumps(raw, default=str)
    logger.warning("Raw response could not be serialized as JSON, using string fallback.")
    return str(raw)


def store_cached_response(cache: BaseCache, key: str, model: BaseModel, ttl: int | None = None) -> None:
    """Store field names for unambiguous round trips, even across overlapping aliases."""
    from instructor.v2.core.response_model import _CACHE_FIELD_NAMES_CONTEXT

    payload = {
        "$instructor_cache": _FORMAT,
        "model": model.model_dump_json(round_trip=True, by_alias=False, context=_CACHE_FIELD_NAMES_CONTEXT),
        "raw": _dump_raw(getattr(model, "_raw_response", None)),
    }
    cache.set(key, json.dumps(payload), ttl=ttl)
    logger.debug("cache store: %s", key)


def _store_cached_result(
    cache: BaseCache, key: str, hint: Any, ttl: int | None, model: Model, wrap: bool, raw: deque[Any] | None, value: Any
) -> Any:
    result = value
    completion = raw[0] if raw else None
    # The cache must validate the same envelope used to prepare the request.
    if wrap and (value is None or isinstance(value, BaseModel) or is_dataclass(value)):
        result = model.model_construct(content=value)
        object.__setattr__(result, "_raw_response", completion)
    if not isinstance(result, BaseModel):
        _warn_unsupported(hint, value)
        return value
    with suppress(ModuleNotFoundError):
        store_cached_response(cache, key, result, ttl=ttl if isinstance(ttl, int) else None)
    return value


def _warn_unsupported(hint: Any, value: Any) -> None:
    name = getattr(hint, "__name__", type(hint).__name__)
    if (args := get_args(hint)) and all(isinstance(arg, type) for arg in args):
        name += "[" + ", ".join(arg.__name__ for arg in args) + "]"
    logging.getLogger("instructor.v2").warning("Caching is not supported for %s (%s).", name, type(value).__name__)


def _cached_call(
    call: _Call,
    send: Callable[[Hooks | None], Any],
    func: Callable[..., Any],
    requested: Any,
    hooks: Hooks | None,
    raw: deque[Any] | None,
    cache: Any,
    namespace: str,
    ttl: int | None,
) -> Any:
    """Use the original prepared request as the key even if validation triggers a retry."""
    from instructor.cache import BaseCache, client_cache_identity, make_request_cache_key
    from instructor.v2.dsl.simple_type import AdapterBase

    model, provider, mode, context, _, args, request, strict = call
    if model is None or not isinstance(cache, BaseCache):
        return send(hooks)
    key = make_request_cache_key(
        request=request,
        args=args,
        response_model=model,
        provider=provider.value,
        mode=mode.value,
        context=context,
        strict=strict,
        namespace=namespace,
        client_identity=client_cache_identity(func),
    )
    if key is None:
        return send(hooks)
    if (hit := load_cached_response(cache, key, model, context=context, strict=strict)) is not None:
        return _restore_result(hit, raw)

    wrap = AdapterBase in model.__mro__
    if wrap and raw is None:
        hooks, raw = _capture_raw(hooks)
    store = partial(_store_cached_result, cache, key, requested, ttl, model, wrap, raw)
    return _map_result(send(hooks), store)


def _restore_result(hit: BaseModel, raw: deque[Any] | None) -> Any:
    from instructor.v2.dsl.simple_type import unwrap_adapter

    if raw is not None:
        raw.append(getattr(hit, "_raw_response", None))
    return unwrap_adapter(hit)
