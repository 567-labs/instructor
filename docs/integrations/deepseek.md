---
title: Structured extraction with DeepSeek
description: Use DeepSeek Flash with Pydantic models, automatic tool selection and validation retries through the OpenAI SDK.
---

# Structured extraction with DeepSeek

Install `instructor[openai]` and set `DEEPSEEK_API_KEY`. Instructor uses
`https://api.deepseek.com` and sends the model ID after the first slash.

## Quick start

```python
import instructor
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int


client = instructor.from_provider("deepseek/deepseek-flash")
messages: list[instructor.Message] = [
    {"role": "user", "content": "Extract the user. Jason is 25 years old."}
]
user = client.create(response_model=User, messages=messages)
print(user.model_dump())
```

For asynchronous use, pass `async_client=True` and await `client.create(...)`.
To wrap an OpenAI client already configured for DeepSeek, use
`instructor.from_deepseek(client, model="deepseek-flash")`.

## Tool choice and retries

DeepSeek enables [thinking mode](https://api-docs.deepseek.com/guides/thinking_mode)
by default. It [rejects named or required tools](https://api-docs.deepseek.com/api/create-chat-completion)
in this mode. Instructor uses `tool_choice="auto"` and validates the tool result.
A validation retry includes the previous assistant message, its
`reasoning_content` when supplied and the matching tool result.

To force the single extraction tool, disable thinking on the request.

```python
user = client.create(
    response_model=User,
    messages=messages,
    extra_body={"thinking": {"type": "disabled"}},
)
```

An explicit `tool_choice` always takes precedence. Check
[DeepSeek's model list](https://api-docs.deepseek.com/quick_start/pricing)
when migrating from an older model ID. See [streaming](../concepts/partial.md)
for incremental extraction.
