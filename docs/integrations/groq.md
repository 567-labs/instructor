---
title: Use Groq with Instructor
description: Install the Groq SDK, choose a model and extract typed records with sync or async clients.
---

# Structured outputs with Groq

Set `GROQ_API_KEY` and install the [Groq](https://console.groq.com/docs/quickstart)
extra.

```sh
uv add "instructor[groq]"
```

The first slash in `groq/openai/gpt-oss-20b` selects the Groq SDK.
The entire remainder, `openai/gpt-oss-20b`, is the [model ID on Groq](https://console.groq.com/docs/model/openai/gpt-oss-20b).
You don't need the OpenAI SDK or an OpenAI API key.

## Sync example

```python
import instructor
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int


client = instructor.from_provider("groq/openai/gpt-oss-20b")
user = client.create(
    response_model=User,
    messages=[{"role": "user", "content": "Jason is 25 years old."}],
)
print(user)
```

## Async example

Reuse the same model with an asynchronous client.

```python
async def extract(text: str) -> User:
    client = instructor.from_provider("groq/openai/gpt-oss-20b", async_client=True)
    return await client.create(
        response_model=User, messages=[{"role": "user", "content": text}]
    )
```

The default uses tools. To request JSON Schema with the native SDK, see
[extracting company facts](../examples/groq.md). Check [model access](https://console.groq.com/docs/models)
and [retired models](https://console.groq.com/docs/deprecations) if a model
is unavailable to your account.
