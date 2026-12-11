---
authors:
- jxnl
categories:
- Performance Optimization
- Cost Reduction
- API Efficiency
- Python Development
comments: true
date: 2023-11-26
description: Choose a cache for repeated structured extractions and measure the requests it avoids.
draft: false
slug: python-caching-llm-optimization
tags:
- Python
- Caching
- Pydantic
- Performance Optimization
- Redis
- OpenAI
- API Cost Optimization
- functools
- diskcache
- LLM Applications
- Production Scaling
- Memory Management
- Distributed Systems
- Async Programming
- Batch Processing
---

# Choose a cache for repeated LLM requests

If two calls should return the same answer, a local response cache
can save a round trip. If different questions share a long passage,
[provider prompt caching](../../concepts/prompt_caching.md) can reuse
part of the input while the provider generates a new answer.

<!-- more -->

*Revised for [Instructor 2.0](../../concepts/migration.md) in December 2026.*

## Try a response cache

The [repository example](https://github.com/567-labs/instructor/blob/main/examples/caching/run.py)
extracts a record twice. It wraps one SDK client for both calls.
After a successful first call, the second revalidates the stored
answer locally. Install `instructor[openai]` and set `OPENAI_API_KEY`.

```python
--8<-- "examples/caching/run.py"
```

The example checks equality. To confirm that a provider request was
skipped, inspect the cache logs or count SDK calls in a test. Two
separate requests can also return identical records.

## Choose where results live

| Storage | Good fit | Check before using |
| --- | --- | --- |
| `AutoCache` | Repeated requests in one Python process | Entries disappear on restart and expire by capacity |
| `DiskCache` | Results reused on one machine | Set an expiry and restrict access to the cache directory |
| A `BaseCache` adapter for Redis | Workers sharing a trusted store | Protect the connection and bound read and write times |

The [cache guide](../../concepts/caching.md) includes setup, key design
and a Redis adapter. It also explains when caching is skipped. Streams,
for example, need to be consumed as they arrive.

### When is a function cache enough?

A `functools.lru_cache` decorator keys on function arguments. If a
provider, tenant, prompt or validation rule changes outside those
arguments, a previous answer may be inappropriate. It also returns
the same cached object, so a caller can mutate what later callers see.

Instructor includes request, schema and context information in its
cache key and revalidates stored output. Use a separate namespace
for each tenant and policy when sharing storage. Change the namespace
when a validator changes but the schema stays the same.

## Measure the benefit

Measure misses, hits and failed validations separately. A concurrent
miss can start another request. A validator that calls a service can
still incur cost on a cache hit.

For example, suppose a miss takes 800 ms, a hit takes 2 ms and 25%
of requests hit the cache. Mean latency is about 601 ms before
accounting for contention or retries. With no repeated inputs, the
cache adds overhead. Use your own workload to decide whether to keep it.

See [usage accounting](../../concepts/usage.md) for provider charges.
Usage attached to a restored response describes the original generation.
