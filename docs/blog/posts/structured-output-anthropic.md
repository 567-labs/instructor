---
authors:
  - jxnl
categories:
  - Anthropic
comments: true
date: 2024-10-23
description: Extract a nested record with Claude and decide when to use prompt caching.
draft: false
tags:
  - Anthropic
  - API Development
  - Pydantic
  - Python
  - LLM Techniques
  - Prompt Caching
---

# Structured Outputs and Prompt Caching with Anthropic

Claude can return a nested record in one response. Instructor builds a
schema from the Python type and validates the returned data.

<!-- more -->

*Revised for [Instructor 2.0](../../concepts/migration.md) in December 2026.*

## Structured outputs with Anthropic and Instructor

Install `instructor[anthropic]` and set `ANTHROPIC_API_KEY`. The
`anthropic/` prefix chooses the Messages API. If you already have
an Anthropic SDK client, see [how to wrap it](../../integrations/anthropic.md).

```python
import instructor
from pydantic import BaseModel


class Property(BaseModel):
    name: str
    value: str


class Profile(BaseModel):
    name: str
    properties: list[Property]


client = instructor.from_provider("anthropic/claude-haiku-5-5")
profile = client.create(
    response_model=Profile,
    messages=[{"role": "user", "content": "Mina likes music and has a blue bike."}],
)
print(profile.model_dump_json())
```

The Python types check the shape of the response. To verify particular
facts, add a [validator that uses the source](../../concepts/validation.md).

## Prompt caching

For repeated questions about a long document, a cache breakpoint can
let Claude reuse the stable part of the prompt. The request still
goes to Anthropic. Check the usage from `create_with_completion` to
see whether the provider reused the input.

- [Configure a prompt cache breakpoint](../../concepts/prompt_caching.md)
- [Interpret Anthropic's cache counters](anthropic-prompt-caching.md)
- [Reuse a validated answer locally](../../concepts/caching.md)
