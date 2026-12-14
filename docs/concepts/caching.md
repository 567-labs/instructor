---
title: Response caching
description: Reuse validated responses in memory, on disk or in Redis. Choose which clients and tenants can share entries.
---

# Cache validated responses

A response-cache hit skips the provider request and validates the stored answer again.
Use it when the same input should produce the same answer. [Provider prompt
caching](prompt_caching.md) reuses work on the input while still generating a new answer.

## Built-in caching

Install `instructor[openai]` and set `OPENAI_API_KEY` for this example.
`AutoCache` needs no extra package. Keep the same client and cache for both calls.

```python
import instructor
from instructor.cache import AutoCache
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int


client = instructor.from_provider("openai/gpt-6-luna", cache=AutoCache())
messages: list[instructor.Message] = [{"role": "user", "content": "John is 30."}]

first = client.create(response_model=User, messages=messages)
second = client.create(response_model=User, messages=messages)
assert first.model_dump() == second.model_dump()
```

If the first call succeeds and its entry is still present, the second makes no
SDK call. `AutoCache()` keeps the 128 most recently used entries in this
process. Set `maxsize` to change the limit. To cache selected calls, pass
`cache=cache` to `create()` instead of the factory. Pass `cache=None` on a
call to bypass a client default.

To confirm a hit, enable `DEBUG` on the `instructor.cache` logger. Look for
`cache store` followed by `cache hit` with the same key. Two answers can
have the same values even when both were generated.

## Which calls can reuse an answer?

The cache stores non-streaming records, including Pydantic models,
[dataclasses and nullable records](maybe.md), and [TypedDicts](typeddicts.md).
A validated `None` from `response_model=User | None` can be a hit.
Raw calls with `response_model=None` bypass the cache.

To cache a scalar or a list, declare it as a field on a model. Bare scalar
and list results, streams and [Decision mode](decisions.md) results aren't
stored. Concurrent misses can each send a request. [Remote media](multimodal.md) and
[LLM validators](semantic_validation.md) can still make their own requests
during preparation or revalidation.

### Cache-key design

The key includes the provider, mode, available SDK endpoint and account settings,
prepared request (including the model and messages), positional arguments,
response schema, validation context, strictness and cache namespace.
Opaque credentials or context values and malformed Unicode can prevent safe
key generation. Instructor then sends the request without using the cache.

Native Anthropic clients can cache responses with a static API key or token.
Changing the key, organization ID or endpoint selects a different entry.
Anthropic clients for Bedrock or Vertex AI, dynamic authentication and
transports with request hooks or cookies bypass the response cache. Anthropic
prompt caching works independently.

A changed schema produces a new key. A change to a validator's implementation
can leave the schema unchanged. A stored answer that fails the current
validator raises a validation error. Change your namespace when you change
validation rules. The lower-level `instructor.cache.make_cache_key` helper
does not reproduce the full key used by the wrapper.

### Cache isolation {#cache-isolation-in-117}

Each patched client has a private namespace by default, even if clients use the
same storage. To share entries across clients or restarts, choose a stable,
nonempty `cache_namespace` for the same endpoint, account, tenant and policy.
Never put credentials in the namespace or reuse it across tenants or
environments. Some SDKs, including native xAI, hide endpoint and credential
settings inside their transport. A shared namespace must distinguish accounts
and endpoints even when Instructor cannot see those settings.

### Raw response reconstruction

A hit bypasses SDK attempt hooks. The raw result of
[`create_with_completion`](raw_response.md) may be a reconstructed object
with attribute access and historical usage. SDK methods may be unavailable.
Do not count cached usage as another provider charge.

## Persistent disk caching

Install `instructor[openai,diskcache]`. Store the cache in a private directory.
Its SQLite database contains serialized results and can include raw responses.
Here, two separately constructed clients can share the same entry.

```python
from contextlib import closing

import instructor
from instructor.cache import DiskCache
from openai import OpenAI
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int


def extract() -> User:
    with OpenAI() as sdk, closing(DiskCache(directory=".instructor_cache")) as cache:
        client = instructor.from_openai(sdk, model="gpt-6-luna")
        return client.create(
            response_model=User,
            messages=[{"role": "user", "content": "John is 30 years old."}],
            cache=cache,
            cache_namespace="openai:demo-account:tenant-a:users-v1",
            cache_ttl=3600,
        )


first = extract()
second = extract()
assert first.model_dump() == second.model_dump()
```

### `cache_ttl` per-call override

`cache_ttl` sets the lifetime in seconds when writing an entry. Reading an
existing entry with a different TTL does not change its expiry. `AutoCache`
ignores TTL. `DiskCache` supports expiry and treats old pickled or file-backed
records as misses.

## Shared Redis caching

For other storage, implement thread-safe, synchronous `BaseCache.get` and
`set` methods. Return `None` on a miss. With the optional `redis` package and
an application-managed connection, an adapter can look like this.

```python
from instructor.cache import BaseCache
from redis import Redis


class RedisCache(BaseCache):
    def __init__(self, store: Redis):
        self.store = store

    def get(self, key: str):
        return self.store.get(key)

    def set(self, key: str, value, ttl: int | None = None) -> None:
        self.store.set(key, value, ex=ttl)
```

Configure Redis with `decode_responses=True` and pass `RedisCache(store)` as
`cache`. Restrict access to the store and apply the same namespace rules as
for disk storage. Cache operations are synchronous even with an async client.
