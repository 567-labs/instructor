---
authors:
- jxnl
categories:
- Anthropic
comments: true
date: 2024-03-20
description: Use an Anthropic SDK client you already own and validate a typed Claude response.
draft: false
tags:
- Anthropic
- API Development
- Pydantic
- Python
- LLM Techniques
---

# Structured Outputs with Anthropic

Thanks to [Shreya](https://twitter.com/shreyaw_) for contributing
Anthropic support. The original integration used JSON extraction.
Instructor 2.0 also supports tools, native JSON Schema and streaming
on compatible models. See the [Claude guide](../../integrations/anthropic.md)
for the current modes and examples.

<!-- more -->

## Reuse an Anthropic client

Install `instructor[anthropic]` and set `ANTHROPIC_API_KEY`. If you already
own the SDK client, wrap that instance and provide the output limit.

```python
import instructor
from anthropic import Anthropic
from pydantic import BaseModel


class Customer(BaseModel):
    name: str
    interests: list[str]


with Anthropic() as sdk:
    client = instructor.from_anthropic(sdk, model="claude-haiku-5-5")
    customer = client.create(
        response_model=Customer,
        messages=[{"role": "user", "content": "Mina likes astronomy and music."}],
        max_tokens=1024,
    )
    print(customer)
```

If you want Instructor to create the SDK client, use
`instructor.from_provider("anthropic/claude-haiku-5-5")`. See
[provider matching](../../concepts/from_provider.md) and
[Claude defaults](../../integrations/model-selection.md#claude-request-defaults).
