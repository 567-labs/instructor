"""Async clients await an AsyncBaseCache instead of blocking the event loop."""

from __future__ import annotations

import asyncio
import logging
import threading
from types import SimpleNamespace
from typing import Any

import instructor
import pytest
from instructor.cache import (
    AsyncBaseCache,
    BaseCache,
    ThreadedCache,
    load_cached_response,
)
from instructor.v2.core.cache_response import (
    aload_cached_response,
    astore_cached_response,
)
from pydantic import BaseModel


class User(BaseModel):
    name: str


class MemoryCache(BaseCache):
    def __init__(self, values: dict[str, Any] | None = None) -> None:
        self.values = {} if values is None else values
        self.threads: set[int] = set()

    def get(self, key: str) -> Any | None:
        self.threads.add(threading.get_ident())
        return self.values.get(key)

    def set(self, key: str, value: Any, ttl: int | None = None) -> None:  # noqa: ARG002
        self.threads.add(threading.get_ident())
        self.values[key] = value


class AsyncMemoryCache(AsyncBaseCache):
    def __init__(self, values: dict[str, Any] | None = None) -> None:
        self.values = {} if values is None else values
        self.gets: list[str] = []
        self.writes: list[tuple[str, Any, int | None]] = []

    async def get(self, key: str) -> Any | None:
        await asyncio.sleep(0)
        self.gets.append(key)
        return self.values.get(key)

    async def set(self, key: str, value: Any, ttl: int | None = None) -> None:
        await asyncio.sleep(0)
        self.values[key] = value
        self.writes.append((key, value, ttl))


def completion(content: str) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
                finish_reason="stop",
            )
        ],
        usage={},
    )


def async_client(calls: list[str], content: str):
    async def complete(*_args: Any, **_kwargs: Any) -> SimpleNamespace:
        calls.append("called")
        return completion(content)

    return instructor.from_litellm(
        complete, mode=instructor.Mode.JSON, async_client=True
    )


MESSAGES = [{"role": "user", "content": "hello"}]


@pytest.mark.asyncio
async def test_async_client_awaits_async_cache_on_miss_and_hit() -> None:
    calls: list[str] = []
    client = async_client(calls, User(name="async").model_dump_json())
    cache = AsyncMemoryCache()

    first = await client.create(
        response_model=User,
        cache=cache,
        cache_ttl=45,
        messages=MESSAGES,
        model="local",
    )
    second = await client.create(
        response_model=User,
        cache=cache,
        cache_ttl=45,
        messages=MESSAGES,
        model="local",
    )

    assert first.model_dump() == second.model_dump() == {"name": "async"}
    assert calls == ["called"]
    assert len(cache.gets) == 2
    assert len(cache.writes) == 1
    key, _value, ttl = cache.writes[0]
    assert ttl == 45
    assert cache.gets == [key, key]


@pytest.mark.asyncio
async def test_async_cache_namespaces_stay_separate() -> None:
    calls: list[str] = []
    client = async_client(calls, User(name="async").model_dump_json())
    cache = AsyncMemoryCache()

    for namespace in ("tenant-a", "tenant-b", "tenant-a"):
        await client.create(
            response_model=User,
            cache=cache,
            cache_namespace=namespace,
            messages=MESSAGES,
            model="local",
        )

    assert calls == ["called", "called"]
    assert len(cache.values) == 2


@pytest.mark.asyncio
async def test_async_cache_keeps_create_with_completion_raw_response() -> None:
    calls: list[str] = []
    client = async_client(calls, User(name="raw").model_dump_json())
    cache = AsyncMemoryCache()

    await client.create_with_completion(
        response_model=User, cache=cache, messages=MESSAGES, model="local"
    )
    model, raw = await client.create_with_completion(
        response_model=User, cache=cache, messages=MESSAGES, model="local"
    )

    assert calls == ["called"]
    assert model.model_dump() == {"name": "raw"}
    assert raw is not None


@pytest.mark.asyncio
async def test_async_cache_skips_and_warns_for_uncacheable_results(caplog) -> None:
    calls: list[str] = []
    client = async_client(calls, '{"content": "plain"}')
    cache = AsyncMemoryCache()

    with caplog.at_level(logging.WARNING, logger="instructor.v2"):
        for _ in range(2):
            await client.create(
                response_model=str, cache=cache, messages=MESSAGES, model="local"
            )

    assert calls == ["called", "called"]
    assert cache.writes == []
    assert any("Caching is not supported" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_threaded_cache_runs_a_blocking_cache_off_the_event_loop() -> None:
    calls: list[str] = []
    client = async_client(calls, User(name="threaded").model_dump_json())
    backing = MemoryCache()

    for _ in range(2):
        result = await client.create(
            response_model=User,
            cache=ThreadedCache(backing),
            messages=MESSAGES,
            model="local",
        )

    assert result.model_dump() == {"name": "threaded"}
    assert calls == ["called"]
    assert len(backing.values) == 1
    assert threading.get_ident() not in backing.threads


@pytest.mark.asyncio
async def test_threaded_cache_forwards_ttl() -> None:
    writes: list[int | None] = []

    class TTLCache(MemoryCache):
        def set(self, key: str, value: Any, ttl: int | None = None) -> None:
            writes.append(ttl)
            super().set(key, value, ttl)

    await ThreadedCache(TTLCache()).set("key", "value", ttl=30)

    assert writes == [30]


@pytest.mark.asyncio
async def test_threaded_cache_forwards_ttl_to_keyword_only_cache() -> None:
    writes: list[int | None] = []

    class KeywordOnlyTTLCache(MemoryCache):
        def set(  # ty: ignore[invalid-method-override] - deliberately keyword-only
            self, key: str, value: Any, *, ttl: int | None = None
        ) -> None:
            writes.append(ttl)
            super().set(key, value, ttl)

    cache = ThreadedCache(KeywordOnlyTTLCache())
    await cache.set("key", "value", ttl=30)

    assert writes == [30]
    assert await cache.get("key") == "value"


def test_threaded_cache_requires_a_base_cache() -> None:
    with pytest.raises(TypeError, match="BaseCache"):
        ThreadedCache(AsyncMemoryCache())  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_async_and_sync_caches_share_the_serialized_format() -> None:
    store: dict[str, Any] = {}
    user = User(name="shared")
    object.__setattr__(user, "_raw_response", {"id": "chatcmpl-1", "choices": []})

    await astore_cached_response(AsyncMemoryCache(store), "key", user, ttl=5)
    from_sync = load_cached_response(MemoryCache(store), "key", User)
    from_async = await aload_cached_response(AsyncMemoryCache(store), "key", User)

    assert from_sync == from_async == user
    assert from_async._raw_response.id == "chatcmpl-1"  # type: ignore[attr-defined]
    assert await aload_cached_response(AsyncMemoryCache(store), "missing", User) is None


def test_sync_client_rejects_an_async_cache_before_calling_the_provider() -> None:
    calls: list[str] = []

    def complete(*_args: Any, **_kwargs: Any) -> SimpleNamespace:
        calls.append("called")
        return completion(User(name="sync").model_dump_json())

    client = instructor.from_litellm(complete, mode=instructor.Mode.JSON)

    with pytest.raises(TypeError, match="AsyncMemoryCache is an AsyncBaseCache"):
        client.create(
            response_model=User,
            cache=AsyncMemoryCache(),
            messages=MESSAGES,
            model="local",
        )
    assert calls == []
