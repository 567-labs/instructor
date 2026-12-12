---
title: Structured outputs with Cerebras
description: Use the native Cerebras client with Instructor, configure generation limits and stream typed results.
---

# Structured outputs with Cerebras

## Quick Start

Install `instructor[cerebras-cloud-sdk]` and set `CEREBRAS_API_KEY`.
The `cerebras/` prefix selects the native SDK. The factory disables
connection warming by default. Pass `warm_tcp_connection=True` to
connect during client setup.

## Sync Example {#simple-user-example-sync}

```python
import instructor
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int


client = instructor.from_provider("cerebras/gpt-oss-120b")
messages: list[instructor.Message] = [
    {"role": "user", "content": "John Smith is 29 years old."}
]
user = client.create(response_model=User, messages=messages)
print(user)
```

## Cerebras request parameters

Pass supported generation options to `client.create`. Use
`max_completion_tokens` for the output limit. The older `max_tokens`
field is forwarded separately, so choose one limit. Check the
[Cerebras API reference](https://inference-docs.cerebras.ai/api-reference/chat-completions)
for model-specific parameters.

## Async Example {#simple-user-example-async}

Set `async_client=True` and [await the request](../concepts/from_provider.md#async-clients).
If you already own a `Cerebras` or `AsyncCerebras` client, use
`instructor.from_cerebras(sdk, model="gpt-oss-120b")`.

## Instructor Modes

The default is `Mode.TOOLS`. Choose `Mode.JSON_SCHEMA` for native
structured output or `Mode.MD_JSON` to request JSON in the prompt.
See the [mode reference](../modes-comparison.md) and check which
protocols your model accepts.

## Streaming Support

For snapshots of one record, reuse `User` and `messages` from above.
This example streams JSON text.

```python
streaming = instructor.from_provider(
    "cerebras/gpt-oss-120b", mode=instructor.Mode.MD_JSON
)
for snapshot in streaming.create_partial(response_model=User, messages=messages):
    print(snapshot)
```

## Iterable Example

To extract several complete records from one input, pass the element type.

```python
records: list[instructor.Message] = [
    {"role": "user", "content": "John is 29. Mia is 33."}
]
for user in streaming.create_iterable(response_model=User, messages=records):
    print(user)
```

## Instructor Hooks

Use a [parse error hook](../concepts/hooks.md) to record failed
validation attempts without logging the response text.

```python
def validation_hook(error: Exception) -> None:
    print(type(error).__name__)


client.on("parse:error", validation_hook)
```
