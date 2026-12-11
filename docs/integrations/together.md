---
title: Get structured outputs from Together AI
description: Use Together's OpenAI-compatible endpoint to extract validated records with Qwen3.8-Flash.
---

# Together AI

Install `instructor[openai]` and set `TOGETHER_API_KEY`.
Instructor uses Together's [Chat Completions endpoint](https://docs.together.ai/docs/openai-api-compatibility)
and defaults to `Mode.TOOLS`. Qwen3.8-Flash supports both function calling
and structured outputs. Check the [serverless catalog](https://docs.together.ai/docs/serverless/models)
before choosing a different model.

```python
import instructor
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int


client = instructor.from_provider("together/Qwen/Qwen3.8-Flash")
messages = [{"role": "user", "content": "Jason is 25 years old."}]
user = client.create(response_model=User, messages=messages)
print(user.model_dump())
```

Only the `together/` prefix is stripped. The API receives the full
`Qwen/Qwen3.8-Flash` model ID. To use an endpoint configured for your
project, pass its `base_url` explicitly.

## Async example

Reuse `User` and `messages` from the first example.

```python
import asyncio


async def extract():
    client = instructor.from_provider("together/Qwen/Qwen3.8-Flash", async_client=True)
    return await client.create(response_model=User, messages=messages)


print(asyncio.run(extract()))
```

See [model selection](model-selection.md) and [retry behavior](../concepts/retrying.md).
