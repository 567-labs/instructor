"""Thread-safe response caches. Pass cache=AutoCache() for a process-local LRU or
cache=DiskCache() for SQLite storage.
"""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from collections import OrderedDict
from contextlib import suppress
from datetime import date, datetime
from enum import Enum
from functools import partial
from stat import S_ISREG
from threading import Lock
from types import FunctionType
from typing import Any, Literal

from pydantic import BaseModel

from instructor._optional import loaded_type, require
from instructor.v2.core.cache_response import load_cached_response as load_cached_response
from instructor.v2.core.cache_response import store_cached_response as store_cached_response
from instructor.v2.core.protocols import Context, Model, Payload
from instructor.v2.core.utils import is_model
from instructor.v2.core.wire_schema import _derived_schema, wire_schema

__all__ = ["BaseCache", "AutoCache", "DiskCache", "make_cache_key"]
_SCALARS = (str, int, float, bool)
_JSON_SCALARS = (*_SCALARS, type(None))
_CONTAINERS = (dict, list, tuple)
_Scope = Literal["request", "client", "context"]


class BaseCache(ABC):
    """Cache backends must implement thread-safe synchronous reads and writes."""

    @abstractmethod
    def get(self, key: str) -> Any | None:
        """Return *None* to indicate a cache miss."""

    @abstractmethod
    def set(self, key: str, value: Any, ttl: int | None = None) -> None:
        """Store a value. Persistent backends may expire it after ttl seconds."""


class AutoCache(BaseCache):
    """Thread-safe in-process LRU cache using :class:`collections.OrderedDict`."""

    def __init__(self, maxsize: int = 128):
        if maxsize <= 0:
            raise ValueError("maxsize must be > 0")
        self._maxsize = maxsize
        self._cache: OrderedDict[str, Any] = OrderedDict()
        self._lock = Lock()

    def get(self, key: str) -> Any | None:
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            return None

    def set(self, key: str, value: Any, ttl: int | None = None) -> None:  # noqa: ARG002
        """In-memory entries expire only on eviction."""
        with self._lock:
            self._cache[key] = value
            self._cache.move_to_end(key)
            if len(self._cache) > self._maxsize:
                self._cache.popitem(last=False)


class DiskCache(BaseCache):
    """Persistent, thread-safe storage for strings, bytes, and JSON values."""

    def __init__(self, directory: str = ".instructor_cache", **kwargs: Any):
        from pathlib import Path

        diskcache = require("diskcache", "diskcache")
        from ._disk import InlineDisk

        if "disk" in kwargs:
            raise TypeError("DiskCache uses its own inline data codec")
        root = Path(directory).expanduser()
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        for name in ("cache.db", "cache.db-wal", "cache.db-shm", "cache.db-journal"):
            with suppress(FileNotFoundError):
                if not S_ISREG((root / name).lstat().st_mode):
                    raise ValueError("DiskCache database files must be local regular files")
        self._cache = diskcache.Cache(str(root), disk=InlineDisk, **kwargs)

    def close(self) -> None:
        """Release the current thread's SQLite connection."""
        self._cache.close()

    def get(self, key: str) -> Any | None:
        from ._disk import UnsafeCacheEntry

        try:
            return self._cache.get(key)
        except UnsafeCacheEntry:
            return None

    def set(self, key: str, value: Any, ttl: int | None = None) -> None:
        self._cache.set(key, value, expire=ttl)


def _canonical_key(key: list[Any]) -> str:
    if key[0] == "str":
        # The wire order compares escaped JSON, including the closing quote.
        return f'["str", {json.encoder.encode_basestring_ascii(key[1])}]'
    return json.dumps(key)


def _canonical_cache_value(value: Any) -> list[Any]:
    if (kind := type(value)) in _SCALARS:
        return [kind.__name__, value]
    if isinstance(value, dict):
        items = [[_canonical_cache_value(key), _canonical_cache_value(item)] for key, item in value.items()]
        items.sort(key=lambda pair: _canonical_key(pair[0]))
        return ["map", items]
    if isinstance(value, (list, tuple)):
        return ["sequence", [_canonical_cache_value(item) for item in value]]
    if isinstance(value, BaseModel):
        return _canonical_cache_value(value.model_dump(exclude_none=True))
    if is_model(value):
        return _canonical_cache_value(wire_schema(value))
    return _encode_scalar(value)


def _encode_scalar(value: object) -> list[Any]:
    match value:
        case None:
            return ["null"]
        case Enum():
            return _canonical_cache_value(value.value)
        case bytes():
            return ["bytes", value.hex()]
        case date():
            return ["datetime" if isinstance(value, datetime) else "date", value.isoformat()]
    if scalar := next((t for t in _SCALARS if isinstance(value, t)), None):
        return [scalar.__name__, value]
    raise TypeError(
        f"Cannot build a cache key for {type(value).__name__}; "
        "use serializable request settings or disable caching for this call"
    )


_GENERATION_FIELDS = (
    "temperature top_p top_k seed max_tokens max_completion_tokens max_output_tokens "
    "frequency_penalty presence_penalty n stop stop_sequences logit_bias reasoning_effort "
    "reasoning thinking config generation_config inferenceConfig additionalModelRequestFields extra_body"
).split()


def _generation_option(name: str, value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(exclude_none=True, exclude={"http_options"})
    if name == "config" and isinstance(value, dict):
        return {k: v for k, v in value.items() if k != "http_options"}
    return value


def _digest(payload: object, *, ascii_json: bool = True) -> str:
    data = json.dumps(payload, sort_keys=True, allow_nan=False, ensure_ascii=ascii_json).encode()
    if ascii_json and b"\\ud" in data:
        # Keep existing keys for valid Unicode, rejecting literal UTF-16 surrogates.
        json.dumps(payload, ensure_ascii=False).encode()
    return hashlib.sha256(data).hexdigest()


def make_cache_key(
    *,
    messages: Any,
    model: str | None,
    response_model: Model | None,
    mode: str | None = None,
    system: Any = None,
    provider: str | None = None,
    namespace: str | None = None,
    request_kwargs: Payload | None = None,
) -> str:
    """Legacy identity includes hoisted system messages and generation settings."""
    payload = {"model": model, "messages": messages, "mode": mode}
    optional = {"provider": provider, "namespace": namespace, "system": system}
    payload.update({k: v for k, v in optional.items() if v is not None})
    if request_kwargs is not None:
        payload["generation"] = {
            k: _generation_option(k, v) for k in _GENERATION_FIELDS if (v := request_kwargs.get(k)) is not None
        }
    if response_model is not None:
        payload["schema"] = wire_schema(response_model)
    return _digest(_canonical_cache_value(payload))


# Re-read these on every call. Rotating credentials and endpoint changes must
# partition the cache even for SDKs wrapped in nested clients and closures.
_SETTINGS = (
    "base_url _base_url api_key _api_key auth_token _token organization project location vertexai "
    "_http_options _custom_headers _custom_query _headers _auth _azure_ad_token _azure_ad_token_provider _credentials"
).split()
_CHILDREN = "_client _api_client _client_wrapper _raw_client httpx_client _httpx_client _async_httpx_client".split()
_ABSENT = object()


def _sdk_settings(obj: Any) -> Payload:
    settings: Payload = {k: v for k in _SETTINGS if (v := getattr(obj, k, _ABSENT)) is not _ABSENT}
    if not isinstance(obj, loaded_type("anthropic._base_client", "BaseClient")):
        return settings

    from anthropic import Anthropic, AsyncAnthropic

    # Hosted credentials and per-request authentication can change outside this snapshot.
    resource = {Anthropic: "Organization", AsyncAnthropic: "AsyncOrganization"}.get(type(obj))
    if (
        resource is None
        or not (settings.get("api_key") or settings.get("auth_token"))
        or obj.credentials is not None
        or obj.custom_auth is not None
        or obj.middleware
        or any(obj._client.event_hooks.values())
        or obj._client.cookies
        or obj._client.params
    ):
        return {"opaque": _ABSENT}
    settings["_credential_headers"] = obj._credential_headers
    # Only the client's own admin API can be omitted. Organization IDs still partition entries.
    org = settings.get("organization")
    if type(org) is loaded_type("anthropic.resources.organization", resource) and getattr(org, "_client", None) is obj:
        del settings["organization"]
    return settings


def _sdk_identity(obj: Any, seen: dict[int, Any]) -> Payload:
    if (owner := getattr(obj, "__self__", None)) is not None:
        return {"bound": _snapshot(owner, seen)}
    result = _sdk_settings(obj)
    for key, value in result.items():
        match key:
            case "base_url" | "_base_url" if value is not None:
                result[key] = str(value)
            case "_headers" if callable(items := getattr(value, "multi_items", None)):
                result[key] = items()
            case "_http_options" if isinstance(value, BaseModel):
                result[key] = dict(value)  # Keep secret field values opaque.
    result.update({k: _snapshot(v, seen) for k in _CHILDREN if (v := getattr(obj, k, None)) is not None})
    return result


def _snapshot(obj: Any, seen: dict[int, Any]) -> Payload:
    if seen.get(id(obj)) is obj:  # Skip missing handles (None) and cycles.
        return {}
    if len(seen) == 128:
        raise ValueError("SDK identity graph too large")
    seen[id(obj)] = obj  # Keep temporary bound methods alive until traversal ends.
    if isinstance(obj, partial):
        return _partial_identity(obj, seen)
    if not isinstance(obj, FunctionType):
        return _sdk_identity(obj, seen)
    cells = obj.__closure__
    return {"captured": {str(i): _snapshot(c.cell_contents, seen) for i, c in enumerate(cells)}} if cells else {}


def _partial_identity(obj: partial[Any], seen: dict[int, Any]) -> Payload:
    kwargs = obj.keywords.copy()
    bound = {"partial": _snapshot(obj.func, seen), "args": obj.args, "kwargs": kwargs}
    # Keep captured SDK settings separate so JSON cannot impersonate a client.
    if settings := _snapshot(kwargs.get("client"), seen):
        del kwargs["client"]
        bound["client"] = settings
    return bound


def client_cache_identity(func: Any) -> Payload:
    """Snapshot mutable SDK endpoint and authentication settings on each call."""
    try:
        return {"bound": {}, **_snapshot(func, {})}
    except (AttributeError, TypeError, ValueError, RecursionError):
        # Incomplete SDK settings, empty cells and unbounded graphs cannot identify an account.
        return {"opaque": _ABSENT}


def _request_mapping(data: dict[Any, Any], scope: _Scope) -> Payload:
    result = {}
    for key, value in data.items():
        if type(key) is not str:
            raise TypeError("Cache identity mappings require string keys")
        result[key] = _request_value(value, scope)
    return result


def _request_value(value: Any, scope: _Scope = "request") -> Any:
    kind = type(value)
    if kind in _JSON_SCALARS:
        return value
    if scope != "request" and kind not in _CONTAINERS:
        raise TypeError(f"Opaque {scope} identity")
    if isinstance(value, dict):
        return _request_mapping(value, scope)
    return _request_extra(value, scope)


def _request_extra(value: Any, scope: _Scope) -> Any:
    # Validation sees Python objects. The provider sees serialized JSON.
    if isinstance(value, (list, tuple)):
        items = [_request_value(v, scope) for v in value]
        return [type(value).__name__, items] if scope == "context" else items
    if BaseModel in type(value).__mro__:
        return _request_value(value.model_dump(mode="json"))
    return _derived_schema(value, _key_schema) if is_model(value) else value


def _key_schema(model: Model) -> Payload:
    return _request_value(model.model_json_schema())


def make_request_cache_key(
    *,
    request: Payload,
    args: tuple[Any, ...],
    response_model: Model,
    provider: str,
    mode: str,
    namespace: str,
    context: Context,
    strict: bool | None,
    client_identity: Payload | None = None,
) -> str | None:
    """Hash the complete request and validation policy. Opaque values disable caching."""
    from instructor.v2.dsl.simple_type import AdapterBase

    try:
        payload = {
            "version": 3 if context is not None else 2,
            "client": _request_value(client_identity, "client"),
            "request": _request_value(request),
            "args": _request_value(args),
            "schema": _derived_schema(response_model, _key_schema),
            "provider": provider,
            "mode": mode,
            "namespace": namespace,
            "context": _request_value(context, "context"),
            "strict": strict,
        }
        if AdapterBase in response_model.__mro__:
            payload["version"] = 4  # Older keys could contain unwrapped records.
        return _digest(payload, ascii_json=context is None)
    except (TypeError, ValueError, AttributeError, RecursionError):
        return None
