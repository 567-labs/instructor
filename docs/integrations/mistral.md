---
draft: false
date: 2025-03-11
title: Structured outputs with Mistral
description: Use Mistral's native SDK for tool calls, JSON Schema, streaming and document extraction.
slug: mistral
tags:
  - patching
authors:
  - shanktt
  - ivanleomk
---

# Structured outputs with Mistral

## Quick Start

Install `instructor[mistral]` and set `MISTRAL_API_KEY`. The
`mistral/` prefix creates a native SDK client. Instructor passes the
model name after the slash to Mistral.

## Sync Example {#simple-user-example-sync}

```python
import instructor
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int


client = instructor.from_provider("mistral/mistral-small-latest")
messages: list[instructor.Message] = [
    {"role": "user", "content": "Jason is 25 years old."}
]
user = client.create(response_model=User, messages=messages)
print(user)
```

## Available Modes

The default, `Mode.TOOLS`, requests a
[function call](https://docs.mistral.ai/inference/conversations/function-calling).
To request Mistral's structured output format, pass
`mode=instructor.Mode.JSON_SCHEMA` to `from_provider`. Use
`Mode.MD_JSON` to supply the schema in the prompt.

If you already configured a Mistral SDK client, wrap it with
`instructor.from_mistral(sdk, model="mistral-small-latest")`.

## Async Example

Create an async client with `from_provider(..., async_client=True)` or
`from_mistral(sdk, use_async=True)` and
[await the request](../concepts/from_provider.md#async-clients).

## Streaming Support

### Streaming Partial Responses

Reuse `User`, `messages` and `client` from the first example.
Fields may be absent from early snapshots.

```python
for snapshot in client.create_partial(response_model=User, messages=messages):
    print(snapshot)
```

### Streaming Iterable Collections

```python
people: list[instructor.Message] = [
    {"role": "user", "content": "Jason is 25. Noor is 31."}
]
for user in client.create_iterable(response_model=User, messages=people):
    print(user)
```

### Async Streaming

```python
import asyncio


async def extract_people() -> list[User]:
    client = instructor.from_provider("mistral/mistral-small-latest", async_client=True)
    stream = client.create_iterable(response_model=User, messages=people)
    return [person async for person in stream]


print(asyncio.run(extract_people()))
```

## Multimodal

For PDF input in `Mode.TOOLS` or `Mode.JSON_SCHEMA`, the Mistral
adapter sends a document URL. Use a URL the service can read. Local
paths and inline PDF bytes aren't supported by that adapter.

```python
from decimal import Decimal


class Receipt(BaseModel):
    total: Decimal
    items: list[str]


url = "https://raw.githubusercontent.com/567-labs/instructor/main/tests/assets/invoice.pdf"
pdf = instructor.PDF.from_url(url)
receipt = client.create(
    response_model=Receipt,
    messages=[{"role": "user", "content": ["Extract the total and line items.", pdf]}],
)
print(receipt)
```

For URLs without a recognized extension, install `instructor[mistral,media]`
so Instructor can check the content type. See
[Mistral's vision guide](https://docs.mistral.ai/inference/conversations/vision)
for image inputs and [nested models](../concepts/models.md) for richer records.
