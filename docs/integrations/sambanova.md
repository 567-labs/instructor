---
title: Use SambaNova with Instructor
description: Send Chat Completions to SambaNova with the OpenAI SDK and validate a typed Python result.
---

# SambaNova Integration

Use the `openai/` prefix with [SambaNova's Chat Completions endpoint](https://docs.sambanova.ai/docs/en/get-started/api-keys-urls).
There is no `sambanova/` prefix. Pass the SambaNova key explicitly so
the SDK doesn't use an OpenAI key from your environment. Check
[which SDK settings carry over](openai-compatible-gateways.md#which-openai-settings-carry-over).

## Installation

Install `instructor[openai]`. Set `SAMBANOVA_API_KEY` and set
`SAMBANOVA_MODEL` to an ID from the
[SambaCloud catalog](https://docs.sambanova.ai/docs/en/models/sambacloud-models).

## Basic Usage

```python
import os

import instructor
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int


client = instructor.from_provider(
    f"openai/{os.environ['SAMBANOVA_MODEL']}",
    base_url="https://api.sambanova.ai/v1",
    api_key=os.environ["SAMBANOVA_API_KEY"],
    mode=instructor.Mode.MD_JSON,
)
user = client.create(
    response_model=User,
    messages=[{"role": "user", "content": "Ivan is 28 years old."}],
)
print(user)
```

This example asks for JSON in the prompt. If your deployment supports
tool calling or JSON Schema, use `Mode.TOOLS` or `Mode.JSON_SCHEMA`
to send the schema through that protocol.

## Async Usage

Set `async_client=True` and [await the request](../concepts/from_provider.md#async-clients).

## Available Models

The SambaCloud catalog lists preview models. For a private SambaStack
deployment, use your deployment's URL, token and model ID.
