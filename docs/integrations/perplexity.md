---
title: Get structured outputs from Perplexity
description: Request a JSON Schema from Sonar and validate the returned text with Pydantic.
---

# Perplexity AI

Install `instructor[openai]` (also available as `instructor[perplexity]`) and set `PERPLEXITY_API_KEY`.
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
user = client.create(
    response_model=User,
    messages=[{"role": "user", "content": "Jason is 25 years old."}],
)
print(user.model_dump())
```

## Supported modes

Keep the default `Mode.MD_JSON`. Despite the historical name, the
Perplexity adapter sends `response_format.type="json_schema"` with the
Pydantic schema. It validates returned JSON and accepts a Markdown fence.
`Mode.PERPLEXITY_JSON` is a deprecated alias.

## Async example

Set `async_client=True` and [await the request](../concepts/from_provider.md#async-clients).
To reuse a configured OpenAI SDK client pointing at Perplexity, call
`instructor.from_perplexity(sdk, model="sonar")`.

The same request can validate [nested models](../concepts/models.md).
Use [`create_with_completion`](../api.md) if you also need the raw response.
