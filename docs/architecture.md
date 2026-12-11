---
title: Instructor architecture
description: Follow a structured request from a Python type to a validated result, including routing, caching, retries and streaming.
---

# Architecture overview

A structured request starts with the Python type you want back. Instructor
uses that type twice. It describes the expected output to the model and
validates the returned data locally. The provider adapter translates between
that common contract and the provider's SDK.

## How providers are matched

Take `openrouter/google/gemini-3.8-flash` as an example.

1. `from_provider()` splits at the first slash. The exact prefix `openrouter`
   selects a registered builder. The model ID is `google/gemini-3.8-flash`.
2. The builder looks up the prefix's `ProviderSpec`. It selects the initial
   mode or normalizes and checks an explicit mode against the registry.
   An unsupported choice fails before SDK construction.
3. The builder configures the OpenAI SDK with OpenRouter's URL and key.
   It binds the same adapter as `from_openrouter(sdk)`. The client identity
   is `Provider.OPENROUTER` and the default mode is `Mode.TOOLS`.
4. On a request, the registry uses the **provider and mode together** to
   resolve the handlers for preparation, parsing and validation retries.
   A `model=` override changes the model for that call only.

Prefix matching requires no model lookup or test request. SDKs can still
perform their own credential discovery. The separate `instructor.utils.providers.get_provider(url)`
compatibility helper recognizes gateway hosts and legacy names in hosts
or proxy paths. The factory never uses it to select credentials or change
the provider.

Google prefixes bind to `Provider.GENAI`. Azure, Databricks and OpenRouter
retain their own identities while sharing OpenAI handlers. Ollama and
LiteLLM use the OpenAI handler key with a local server or a completion
function. See [prefixes and default modes](concepts/from_provider.md#supported-providers)
and [which SDK settings carry over to a gateway](integrations/openai-compatible-gateways.md#which-openai-settings-carry-over).

### When OpenAI switches endpoints

A Chat request can switch to Responses when all of these conditions hold.

- The OpenAI client uses `Mode.TOOLS` and has a `response_model` for this call.
- The SDK host is `api.openai.com` or a subdomain of it.
- The effective model ID or its dated snapshot has a [Responses rule](integrations/model-selection.md#openai-request-defaults).

The Responses adapter selects structured text or a function according to
that model's rule. The switch sets `store=False` unless the caller overrides
it. Raw Chat requests, unrecognized model IDs and custom gateway hosts keep
Chat. You can also [select Responses explicitly](integrations/openai-responses.md).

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
On routes that support raw output, `response_model=None` returns the SDK
response. [Native xAI](integrations/xai.md) shares preparation, caching
and parsing. Its single-schema modes skip the retry loop and raise errors
directly. Its parallel mode uses the loop.
[`Mode.DECISIONS`](concepts/decisions.md) selects a separate client
before the factory looks up an extraction adapter.

## Minimal code paths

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
declared model. [Tool name matching](integrations/deprecations.md#matching-a-tool-reply-to-the-request)
also applies to single records. When an SDK has already decoded JSON
arguments, the parser preserves JSON validation rules for types such
as dates and UUIDs.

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
The registry's `client_modes()` supplies the mode table and the choices
reported in `ModeError`.
Keep provider payloads, stream events and correction formats inside the
adapter. Reuse an existing builder in `instructor/v2/auto_client.py` when
the SDK setup is the same. Run `python -m scripts.provider_reference --write`
to refresh the generated tables and public bindings. The docs tests flag
stale entries.

See the [repository map](repository-overview.md) and
[contributor guide](contributing.md#adding-support-for-new-llm-providers).
