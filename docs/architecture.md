---
title: Instructor architecture
description: Follow a structured request from a Python type to a validated result, including routing, caching, retries and streaming.
---

# Architecture Overview

Instructor uses the requested Python type to describe the output to the
provider and validate the returned data locally.

## How providers are matched

`from_provider()` looks up the exact prefix before the first slash in
`ProviderSpec`. That entry names the SDK, wrapper and [default mode](concepts/from_provider.md#supported-providers).
The factory checks the requested mode before loading the SDK. Groq, Fireworks
and Cerebras use their own SDKs with the OpenAI Chat handlers.

For `openrouter/google/gemini-3.8-flash`, it creates an OpenAI client with
[OpenRouter’s URL and key](integrations/openrouter.md), then calls `from_openrouter`
with `google/gemini-3.8-flash` intact. The registry selects request, parsing
and retry handlers by **provider and mode**, here `Provider.OPENROUTER` and
`Mode.TOOLS`. A URL never selects the provider or its credentials.

### When OpenAI switches endpoints

On a structured `Mode.TOOLS` call, the OpenAI adapter checks the
[model rule](integrations/model-selection.md#openai-request-defaults)
and SDK host. A per-call `model=` can select Responses on `api.openai.com`
or its subdomains. Automatic switches default to `store=False`.
[Explicit Responses calls](integrations/openai-responses.md) follow the SDK default.

## High-Level Flow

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

Streams return lazy iterators. On routes supporting raw output,
`response_model=None` returns the SDK response. [Native xAI](integrations/xai.md)
uses the retry loop only in parallel mode. [Decisions](concepts/decisions.md)
uses a separate client.

## Minimal Code Paths

### Synchronous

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

[Async clients](concepts/from_provider.md#async-clients) await the SDK call
and share the same preparation, parsing and usage accounting.

## Streaming, Partial, Parallel

### Streaming Iterable

[Iterable results](concepts/iterable.md) yield validated items as they close.
Each request owns its decoder. Sync and async streams both call `feed()`
for each event and `finish()` at the end to check for incomplete output.
Close the iterator if you stop early.

### Partial Objects

[Partial snapshots](concepts/partial.md) can change as more text arrives.
Once delivery starts, errors reach the caller without replaying the stream.

### Parallel Tools

[Parallel tools](concepts/parallel.md) match each call to its declared model.
[Tool names](integrations/deprecations.md#matching-a-tool-reply-to-the-request)
also matter for single records. Decoded arguments retain JSON validation rules.

## Hooks and Retry

Retries keep the handlers that prepared the first attempt.
[Hooks](concepts/hooks.md) observe attempts and cumulative usage.
A [token budget](concepts/retrying.md#limit-validation-retry-cost) limits
additional validation attempts. SDK retries happen within each attempt.

## Where Multimodal Conversion Happens

During preparation the adapter encodes [media](concepts/multimodal.md)
for the selected endpoint. Context can render templates before the request
is keyed for [caching](concepts/caching.md). A cache hit is validated again
against the current model and context.

## Error Handling at a Glance

Incomplete output and budget errors stop the retry loop. [Failed attempts](concepts/error_handling.md)
can contain sensitive inputs or completions. Keep them out of public bug reports.

## Extensibility Notes

Declare capabilities in `instructor/v2/core/provider_specs.py`. Keep
payloads, stream events and correction formats inside the adapter. See
the [repository map](repository-overview.md) and
[provider checklist](contributing.md#adding-support-for-new-llm-providers).
