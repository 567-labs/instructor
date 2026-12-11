---
title: Get the provider response alongside a validated result
description: Use create_with_completion to read the response ID, model and token usage for records, lists and scalar results.
---

# Get the raw completion

Use `create_with_completion` when you need both the validated value and
the provider response. On a successful retry, the second value is the
completion from the successful attempt. Supported providers' usage
counters can include earlier validation attempts.

Install `instructor[openai]` and set `OPENAI_API_KEY`.

```python
import instructor
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int


client = instructor.from_provider("openai/gpt-6-luna")
messages = [{"role": "user", "content": "Extract the user. Jason is 25 years old."}]
user, completion = client.create_with_completion(response_model=User, messages=messages)
print(user.model_dump(), completion.id, completion.model)
```

The same method works with scalars such as `int`. Depending on the
endpoint, the raw object can be a Chat Completion or a Responses API
response. Inspect only the fields you need. The full object can contain
private text or tool arguments.

## Raw response with a list response model

A materialized list retains its completion and any known cumulative
usage. Slices preserve both. Use the tuple return if your code is typed
against the standard `list` interface.

```python
users, raw = client.create_with_completion(
    response_model=list[User],
    messages=[{"role": "user", "content": "Jason is 25 and Ivan is 30."}],
)
print([user.name for user in users], raw.id)
```

Instructor's `ListResponse` also exposes `get_raw_response()` and
`get_total_usage()`. A cached result can carry historical provider
metadata without charging the tokens again. See [usage accounting](usage.md).

## Anthropic raw response

Install `instructor[anthropic]` and set `ANTHROPIC_API_KEY`. Reuse
`User` and `messages` from the first example.

```python
client = instructor.from_provider("anthropic/claude-haiku-5-5")
user, message = client.create_with_completion(response_model=User, messages=messages)
print(user.name, message.id, message.stop_reason)
```

Use [hooks](hooks.md) to observe each attempt separately. With an async
client, await `client.create_with_completion(...)`.
