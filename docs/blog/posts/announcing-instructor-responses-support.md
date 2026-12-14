---
authors:
  - ivanleomk
categories:
  - instructor
comments: true
date: 2025-05-11
description: Use the OpenAI Responses API through Instructor and check which endpoint a request will use.
draft: false
tags:
  - LLMs
  - OpenAI
  - Instructor
---

# Announcing Responses API support

Instructor lets you supply a Pydantic response model to OpenAI's
Responses API. You can select Responses directly or let Instructor
choose the endpoint for a supported model.

<!-- more -->

*Revised for [Instructor 2.0](../../concepts/migration.md) in December 2026.*

## Getting started

Install `instructor[openai]` and set `OPENAI_API_KEY`. To explicitly
use Responses, call `client.responses.create`.

```python
import instructor
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int


client = instructor.from_provider("openai/gpt-6.2-sol")
profile = client.responses.create(
    input="Ivan is 28 years old.",
    response_model=User,
    store=False,
)
print(profile)
```

## Choosing the endpoint

On the OpenAI host, a structured `client.create` call in the default
mode switches to Responses for model IDs with a
[Responses rule](../../integrations/model-selection.md#openai-request-defaults).
A custom Chat Completions gateway keeps its endpoint. The
[architecture guide](../../architecture.md) describes the checks.

Existing clients using `Mode.RESPONSES_TOOLS` use a function for the
structured result. To use web search or file search, supply the tool
explicitly. Built-in tools can incur additional charges. Check the
original response for citations before relying on model-generated URLs.

See the [Responses guide](../../integrations/openai-responses.md) for
structured text, built-in tools, streaming and asynchronous requests.
