---
title: Get structured outputs from Perplexity
description: Request a JSON Schema from Sonar and validate the returned text with Pydantic.
---

# Perplexity AI

Install `instructor[perplexity]` and set `PERPLEXITY_API_KEY`.
The [Sonar integration](https://docs.perplexity.ai/docs/sonar/models/sonar)
uses an OpenAI-compatible client pointed at Perplexity.

## Sync example

```python
import instructor
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int


client = instructor.from_provider("perplexity/sonar")
messages = [{"role": "user", "content": "Jason is 25 years old."}]
user = client.create(response_model=User, messages=messages)
print(user.model_dump())
```

## Supported modes

Keep the default `Mode.MD_JSON`. Despite the historical name, the
Perplexity adapter sends `response_format.type="json_schema"` with the
Pydantic schema. It validates returned JSON and accepts a Markdown fence.
`Mode.PERPLEXITY_JSON` is a deprecated alias.

## Async example

Reuse `User` and `messages` from the first example.

```python
import asyncio


async def extract():
    client = instructor.from_provider("perplexity/sonar", async_client=True)
    return await client.create(response_model=User, messages=messages)


print(asyncio.run(extract()))
```

The same request can validate [nested models](../concepts/models.md).
Use [`create_with_completion`](../api.md) if you also need the raw response.
