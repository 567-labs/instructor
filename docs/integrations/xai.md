---
title: Structured outputs with xAI
description: Use the native xAI SDK with Grok, choose a tool or JSON Schema and stream Pydantic results.
---

# Structured outputs with xAI

## Quick start

Install `instructor[xai]` and set `XAI_API_KEY`. The `xai/` prefix
uses the native xAI SDK. To wrap a configured SDK client, use
`instructor.from_xai(sdk, model="grok-4.20-reasoning")`.

## Sync example {#simple-user-example-sync}

```python
import instructor
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int


client = instructor.from_provider("xai/grok-4.20-reasoning")
messages: list[instructor.Message] = [
    {"role": "user", "content": "Jason is 25 years old."}
]
user = client.create(response_model=User, messages=messages)
print(user)
```

## Async example {#simple-user-example-async}

Create the asynchronous SDK client inside the event loop that uses it.
This example reuses `User` and `messages` from above.

```python
import asyncio


async def extract() -> User:
    client = instructor.from_provider("xai/grok-4.20-reasoning", async_client=True)
    return await client.create(response_model=User, messages=messages)


print(asyncio.run(extract()))
```

## Instructor modes

The default `Mode.TOOLS` requests a function named after the response
class. For native structured text, select `Mode.JSON_SCHEMA` when you
create the client.

```python
client = instructor.from_provider(
    "xai/grok-4.20-reasoning", mode=instructor.Mode.JSON_SCHEMA
)
```

`Mode.MD_JSON` asks for JSON in the prompt. `Mode.JSON` is unsupported
on the native SDK. For several record types, use
[`Mode.PARALLEL_TOOLS`](../concepts/parallel.md) with an iterable of a union.

## Streaming support

For tools, JSON Schema and prompt-based JSON, `create_partial` yields
snapshots of one record. `create_iterable` yields individual records.
The parallel-tools mode requires a non-streaming request.

```python
for snapshot in client.create_partial(response_model=User, messages=messages):
    print(snapshot)
```

## Templates and caching

Pass `context` to `create` for Pydantic validators. Install
`instructor[xai,templates]` to render Jinja variables in messages.
See [response caching](../concepts/caching.md) for eligible requests.
If you share a cache across clients, use a separate `cache_namespace`
for each account and endpoint. The SDK's gRPC credentials are opaque.

## Limitations

In the three single-schema modes, validation failures surface directly.
`max_retries` doesn't trigger another model call. Only `Mode.PARALLEL_TOOLS`
supports Instructor validation retries and compact feedback.
The native xAI integration doesn't accept `token_budget`.

## Available models

See [Grok's capabilities](https://docs.x.ai/developers/models/grok-4.20-reasoning)
and the [provider guide](../concepts/from_provider.md).
