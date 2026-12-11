---
title: Instructor architecture
description: Follow a structured request from a Python type to a validated result, including routing, caching, retries and streaming.
---

# Architecture overview

A structured request starts with the Python type you want back. Instructor
uses that type twice. It describes the expected output to the model and
validates the returned data locally. The provider adapter translates between
that common contract and the provider's SDK.

## High-level flow

```mermaid
flowchart TD
    A[Client defaults and call options] --> B[Select endpoint and handlers]
    B --> C[Prepare schema and messages]
    C --> D{Restorable cache entry?}
    D -->|Yes| E[Revalidate under current context]
    D -->|No or cache disabled| F[Call provider]
    F --> G[Record usage and parse]
    G -->|Valid| H[Store eligible result]
    G -->|Recoverable failure| I{Another attempt allowed?}
    I -->|Yes| J[Prepare correction]
    J --> F
    I -->|No| K[Raise with attempt details]
    G -->|Refusal or incomplete output| K
    H --> L[Return typed value]
    E --> L
```

This is the ordinary patched request path. A stream returns a lazy iterator.
A call without a response model returns the SDK response. The native xAI
adapter and the Decisions API have separate call paths.

## Minimal code paths

### Synchronous

`from_provider()` loads the selected SDK and binds its call. You can also
[wrap an existing client](concepts/from_provider.md). The wrapper merges
client defaults with per-call options. Explicit call options take precedence.
[Model defaults](integrations/model-selection.md) describe when a structured
OpenAI call uses Responses and when Claude chooses a tool automatically.

To inspect a single provider's prepared request without sending it, resolve
its handlers directly. This bypasses client defaults and endpoint selection.

```python
from pydantic import BaseModel

from instructor import Mode, Provider
from instructor.v2.core.registry import mode_registry


class Line(BaseModel):
    units: int


handlers = mode_registry.get_handlers(Provider.OPENAI, Mode.TOOLS)
_, request = handlers.prepare(Line, {"messages": []}, parallel=False)
function = request["tools"][0]["function"]
assert function["name"] == "Line"
assert function["parameters"]["required"] == ["units"]
```

### Asynchronous

Pass `async_client=True` to `from_provider()`, then await `client.create()`.
The async retry loop awaits the SDK and uses the same preparation, parsing
and accounting rules. Iterate an async stream with `async for`.

## Streaming, partial, parallel

### Streaming iterable

[Iterable results](concepts/iterable.md) yield validated items as they close.
Each request owns its parser state. Close the iterator if you stop early.

### Partial objects

[Partial results](concepts/partial.md) expose provisional snapshots.
`snapshot_interval` controls how often snapshots are emitted. An unfinished
field can change as more text arrives. An error after delivery reaches the
caller without replaying the stream.

### Parallel tools

[Parallel tools](concepts/parallel.md) match each function call to its
declared model. This is a separate mode from streaming a list of one type.

## Hooks and retry

The registry resolves one set of handlers for a patched request. A new
registration changes future requests. An in-progress retry keeps the
handlers that prepared its first attempt.

Integer `max_retries` counts additional attempts. A custom Tenacity policy
controls its own schedule. SDK transport retries happen inside a provider
call. [Hooks](concepts/hooks.md) observe attempts and cumulative usage.
A [token budget](concepts/retrying.md#limit-validation-retry-cost) stops
additional validation attempts when the remaining allowance is exhausted or
usage cannot be verified. It cannot cap the first call's cost.

## Where multimodal conversion happens

During preparation the adapter encodes [media](concepts/multimodal.md)
for the selected endpoint. Context can render templates before the request
is keyed for [caching](concepts/caching.md). A cache hit is validated again
against the current model and context.

## Error handling at a glance

Invalid output can trigger a provider-specific correction. Incomplete output
and budget errors stop the retry loop. Failed attempts may contain sensitive
inputs or completions. Avoid putting them in logs or public bug reports.
See [error handling](concepts/error_handling.md) and
[validation](concepts/validation.md).

## Extensibility notes

Built-in providers declare capabilities in `instructor/v2/core/provider_specs.py`.
Their SDK and handlers load on demand. Keep provider payloads, stream events
and correction formats inside the adapter. The shared runtime owns policy,
resource cleanup and validation.

See the [repository map](repository-overview.md) and
[contributor guide](contributing.md#adding-support-for-new-llm-providers).
