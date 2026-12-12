---
title: Structured outputs with Fireworks AI
description: Choose a Fireworks model using its full model path and stream validated Python records.
---

# Structured outputs with Fireworks AI

## Quick Start

Install `instructor[fireworks-ai]` and set `FIREWORKS_API_KEY`.
The `fireworks/` prefix selects the native Fireworks SDK. Keep the
whole model path after the first slash, including `accounts/`.

## Sync Example {#simple-user-example-sync}

```python
import instructor
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int


client = instructor.from_provider("fireworks/accounts/fireworks/models/kimi-k2p5")
messages: list[instructor.Message] = [
    {"role": "user", "content": "Jason is 25 years old."}
]
user = client.create(response_model=User, messages=messages)
print(user)
```

## Async Example {#simple-user-example-async}

Set `async_client=True` and [await the request](../concepts/from_provider.md#async-clients).
To reuse a `Fireworks` or `AsyncFireworks` client, pass it to
`instructor.from_fireworks(sdk, model="accounts/fireworks/models/kimi-k2p5")`.

## Instructor Modes

`Mode.TOOLS` uses function calling. See the [mode reference](../modes-comparison.md)
for JSON options. Choose a [Fireworks model](https://docs.fireworks.ai/)
that supports your selected request format.

## Streaming Support

The examples below reuse the client and type from the first example.

### Partial Streaming Example

`create_partial` yields snapshots of a record. Early fields can be incomplete.

```python
for snapshot in client.create_partial(response_model=User, messages=messages):
    print(snapshot)
```

## Iterable Example

`create_iterable` yields complete records from a single response.

```python
records: list[instructor.Message] = [
    {"role": "user", "content": "Jason is 25. Sarah is 30. Mike is 28."}
]
for user in client.create_iterable(response_model=User, messages=records):
    print(user)
```

For nested data, see [response models](../concepts/models.md).
