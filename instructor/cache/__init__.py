"""Thread-safe response caches. Pass cache=AutoCache() for a process-local LRU or
cache=DiskCache() for SQLite storage.
"""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from collections import OrderedDict
from datetime import date, datetime
from enum import Enum
from functools import partial
from threading import Lock
from types import FunctionType
from typing import Any, Literal

from pydantic import BaseModel

from instructor._optional import require
from instructor.v2.core.cache_response import load_cached_response as load_cached_response
from instructor.v2.core.cache_response import store_cached_response as store_cached_response
from instructor.v2.core.protocols import Context, Model, Payload
from instructor.v2.core.utils import is_model
from instructor.v2.core.wire_schema import _derived_schema, wire_schema

__all__ = ["BaseCache", "AutoCache", "DiskCache", "make_cache_key"]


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
            path = root / name
            if path.is_symlink() or (path.exists() and not path.is_file()):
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


def _canonical_cache_value(value: Any) -> Any:
    if type(value) in (str, int, float, bool):
        return [type(value).__name__, value]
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
    if isinstance(value, Enum):
        return _canonical_cache_value(value.value)
    return _encode_scalar(value)


def _encode_scalar(value: object) -> list[Any]:
    if value is None:
        return ["null"]
    for scalar in (str, int, float):
        if isinstance(value, scalar):
            return [scalar.__name__, value]
    if isinstance(value, bytes):
        return ["bytes", value.hex()]
    if isinstance(value, date):
        return ["datetime" if isinstance(value, datetime) else "date", value.isoformat()]
    raise TypeError(
        f"Cannot build a cache key for {type(value).__name__}; "
        "use serializable request settings or disable caching for this call"
    )


_GENERATION_FIELDS = (
    "temperature top_p top_k seed max_tokens max_completion_tokens max_output_tokens "
    "frequency_penalty presence_penalty n stop stop_sequences logit_bias reasoning_effort "
    "reasoning thinking config generation_config inferenceConfig additionalModelRequestFields extra_body"
).split()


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
    for key, value in (("provider", provider), ("namespace", namespace), ("system", system)):
        if value is not None:
            payload[key] = value
    if request_kwargs is not None:
        generation = {}
        for name in _GENERATION_FIELDS:
            if (option := request_kwargs.get(name)) is None:
                continue
            if isinstance(option, BaseModel):
                option = option.model_dump(exclude_none=True, exclude={"http_options"})
            elif name == "config" and isinstance(option, dict):
                option = {k: v for k, v in option.items() if k != "http_options"}
            generation[name] = option
        payload["generation"] = generation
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
    result = {}
    for name in _SETTINGS:
        if (value := getattr(obj, name, _ABSENT)) is not _ABSENT:
            if name in {"base_url", "_base_url"} and value is not None:
                value = str(value)
            elif name == "_headers" and callable(items := getattr(value, "multi_items", None)):
                value = items()
            elif name == "_http_options" and isinstance(value, BaseModel):
                # Google HTTP settings are fields. Keep secret values opaque.
                value = dict(value)
            result[name] = value
    return result


def client_cache_identity(func: Any) -> Payload:
    """Snapshot mutable SDK endpoint and authentication settings on each call."""
    seen: dict[int, Any] = {}

    def snapshot(obj: Any) -> Payload:
        if obj is None or id(obj) in seen:
            return {}
        if len(seen) == 128:
            raise ValueError("SDK identity graph too large")
        seen[id(obj)] = obj  # Keep temporary bound methods alive until traversal ends.
        if isinstance(obj, partial):
            kwargs = obj.keywords.copy()
            bound = {"partial": snapshot(obj.func), "args": obj.args, "kwargs": kwargs}
            # The Responses mapper binds the SDK by keyword. Hash its settings
            # separately so a JSON object cannot impersonate a captured client.
            if "client" in kwargs and (settings := snapshot(kwargs["client"])):
                del kwargs["client"]
                bound["client"] = settings
            return bound
        if isinstance(obj, FunctionType):
            if obj.__closure__:
                return {"captured": {str(i): snapshot(c.cell_contents) for i, c in enumerate(obj.__closure__)}}
            return {}
        if (owner := getattr(obj, "__self__", None)) is not None:
            return {"bound": snapshot(owner)}
        settings = _sdk_settings(obj)
        settings.update({k: snapshot(v) for k in _CHILDREN if (v := getattr(obj, k, None)) is not None})
        return settings

    try:
        return {"bound": {}, **snapshot(func)}
    except (ValueError, RecursionError):
        # Empty cells and unbounded SDK graphs cannot safely identify an account.
        return {"opaque": _ABSENT}
    finally:
        seen.clear()


def _request_value(value: Any, scope: Literal["request", "client", "context"] = "request") -> Any:
    # Validation sees Python objects; the provider sees serialized JSON.
    kind = type(value)
    if value is None or kind in (str, int, bool, float):
        return value
    if scope != "request" and kind not in (dict, list, tuple):
        raise TypeError(f"Opaque {scope} identity")
    if isinstance(value, dict):
        result = {}
        for k, v in value.items():
            if type(k) is not str:
                raise TypeError("Cache identity mappings require string keys")
            result[k] = _request_value(v, scope)
        return result
    if isinstance(value, (list, tuple)):
        items = [_request_value(v, scope) for v in value]
        return [kind.__name__, items] if scope == "context" else items
    if BaseModel in kind.__mro__:
        return _request_value(value.model_dump(mode="json"))
    if is_model(value):
        return _derived_schema(value, _key_schema)
    return value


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
