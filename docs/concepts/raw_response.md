---
title: Get the provider response alongside a validated result
description: Use create_with_completion to read the response ID, model and token usage for records, lists and scalar results.
---

# Get the raw completion

Use `create_with_completion` when you need both the validated value and
the provider response. On a successful retry, the second value is the
completion from the successful attempt. Supported providers' usage
counters can include earlier validation attempts. A [cached
record](caching.md) can return reconstructed provider metadata without
incurring another provider charge.

Install `instructor[openai]` and set `OPENAI_API_KEY`.

```python
import instructor
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int


client = instructor.from_provider("openai/gpt-6-luna")
messages: list[instructor.Message] = [{"role": "user", "content": "Jason is 25."}]
user, completion = client.create_with_completion(response_model=User, messages=messages)
print(user.model_dump(), completion.id, completion.model)
```

The same method works with scalars such as `int`. Depending on the
endpoint, the raw object can be a Chat Completion or a Responses API
response. Inspect only the fields you need. The full object can contain
private text or tool arguments.

## Raw response with a list response model

For several records, change the response type above to `list[User]`.
The first value is a [materialized list](lists.md). The second is the
completion for the whole collection. A list retains its completion and
any known cumulative usage when sliced.

Instructor's `ListResponse` also exposes `get_raw_response()` and
`get_total_usage()`. See [usage accounting](usage.md).

## Anthropic raw response

Install `instructor[anthropic]`, set `ANTHROPIC_API_KEY` and replace
the provider string above with `anthropic/claude-haiku-5-5`.
`completion` is then a Message with `id`, `model`, `usage` and
`stop_reason`.

Use [hooks](hooks.md) to observe each attempt separately. With an async
client, await `client.create_with_completion(...)`.
