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
from instructor.v2.core.utils import _per_revision, reject_async_validators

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
    opaque = {"default", "metadata"} if isinstance(kind, str) else ()
    result = {k: v if k in opaque else _field_name_schema(v, by_alias=by_alias) for k, v in node.items()}
    if not by_alias and kind in ("model-field", "typed-dict-field", "dataclass-field"):
        result.pop("validation_alias", None)
    if kind in ("model", "typed-dict", "dataclass"):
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
    data = _decode(cached)
    if not isinstance(data, dict) or not isinstance(inner := data.get("model"), str):
        return validate(cached)

    tagged = data.get("$instructor_cache") == _FORMAT
    allowed = {"model", "raw", "$instructor_cache"} if tagged else {"model", "raw"}
    raw = data.get("raw")
    if not data.keys() <= allowed or (raw is not None and not isinstance(raw, str)):
        return validate(cached)
    if tagged:
        model = validate(inner, False)
    else:
        model, raw = _untagged(response_model, validate, cached, inner, raw)
    if raw is not None:
        value = _decode(raw, fallback=raw)
        if isinstance(value, dict) and value.keys() & {"id", "object", "model", "choices"}:
            value = json.loads(raw, object_hook=lambda fields: SimpleNamespace(**fields))
        object.__setattr__(model, "_raw_response", value)
    return model


def _untagged(
    model: type[M], validate: Callable[..., M], cached: str, inner: str, raw: str | None
) -> tuple[M, str | None]:
    """Legacy entries used aliases, Python names, or business fields called model and raw."""
    fields = _decode(inner)
    names = isinstance(fields, dict) and fields.keys() == model.model_fields.keys()
    for alias in (False, True) if names else (True,):
        try:
            return validate(inner, alias), raw
        except ValidationError as exc:
            if {e["type"] for e in exc.errors(include_input=False)} - {"json_invalid", "model_type", "missing"}:
                raise
            invalid = exc
    try:
        return validate(cached), None
    except ValidationError:
        raise invalid from None


def _decode(value: Any, fallback: Any = None) -> Any:
    try:
        return json.loads(value)
    except (TypeError, ValueError, RecursionError):
        return fallback


def _dump_raw(raw: Any) -> str | None:
    if raw is None:
        return None
    try:
        return raw.model_dump_json()
    except (AttributeError, TypeError):
        try:
            return json.dumps(raw, default=str)
        except (TypeError, ValueError):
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
    cache: Any, key: str, requested_model: Any, ttl: int | None, adapter: Any, raw: deque[Any] | None, value: Any
) -> Any:
    result = value
    # The cache must validate the same envelope used to prepare the request.
    if adapter is not None and (result is None or isinstance(result, BaseModel) or is_dataclass(result)):
        result = adapter.model_construct(content=result)
        object.__setattr__(result, "_raw_response", raw[0] if raw else None)
    if isinstance(result, BaseModel):
        with suppress(ModuleNotFoundError):
            store_cached_response(cache, key, result, ttl=ttl)
        return value

    name = getattr(requested_model, "__name__", type(requested_model).__name__)
    args = get_args(requested_model)
    if args and all(isinstance(arg, type) for arg in args):
        name += "[" + ", ".join(arg.__name__ for arg in args) + "]"
    logging.getLogger("instructor.v2").warning("Caching is not supported for %s (%s).", name, type(value).__name__)
    return value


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
    from instructor.v2.dsl.simple_type import AdapterBase, unwrap_adapter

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
    hit = load_cached_response(cache, key, model, context=context, strict=strict)
    if hit is not None:
        if raw is not None:
            raw.append(getattr(hit, "_raw_response", None))
        return unwrap_adapter(hit)

    adapter = model if issubclass(model, AdapterBase) else None
    if adapter is not None and raw is None:
        hooks, raw = _capture_raw(hooks)
    store = partial(_store_cached_result, cache, key, requested, ttl if isinstance(ttl, int) else None, adapter, raw)
    result = send(hooks)
    if inspect.iscoroutine(result):

        async def complete():
            return store(await result)

        return complete()
    return store(result)
