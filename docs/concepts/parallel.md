---
title: Parallel tools
description: Validate several named tool calls in a single response and choose between parallel tools and an array schema.
---

# Parallel tools

Use `Mode.PARALLEL_TOOLS` when the model should choose among several
named schemas in a single response. Instructor returns typed arguments
in response order. Your application decides which actions to run.

## Understanding parallel tool calling

Set `response_model` to an `Iterable` of the possible Pydantic models.
This example uses `instructor[openai]` and `OPENAI_API_KEY`.

```python
from collections.abc import Iterable
from typing import Literal

import instructor
from pydantic import BaseModel


class Weather(BaseModel):
    city: str
    units: Literal["imperial", "metric"]


class Search(BaseModel):
    query: str


client = instructor.from_provider(
    "openai/gpt-6-luna", mode=instructor.Mode.PARALLEL_TOOLS
)
actions = client.create(
    messages=[
        {
            "role": "user",
            "content": "Get the temperature in Toronto in Celsius and search for train times.",
        }
    ],
    response_model=Iterable[Weather | Search],
    max_retries=1,
)

for action in actions:
    if isinstance(action, Weather):
        print(action.city, action.units)
    else:
        print(action.query)
```

The same response type works with other adapters that register
`PARALLEL_TOOLS`. Check the [mode table](../modes-comparison.md#mode-compatibility-list)
and whether your model supports multiple calls. For
[Anthropic](../integrations/anthropic.md) or
[Vertex AI](../integrations/vertex.md), change the [provider and
credentials](from_provider.md) and keep the mode and response type.

## How names and arguments are matched

Instructor registers one tool per model. Keep the names distinct.
Google uses the Python class name. In parallel mode, OpenAI,
Anthropic and native xAI use the schema title, which defaults to
the class name.

For a non-streaming response, the shared parser looks up each tool by
name and validates its arguments against the corresponding model.
Missing calls, unknown names and invalid arguments fail validation. If
the [retry policy](retrying.md) permits, Instructor asks for a correction.
It validates the entire group before returning any results. If an empty
collection is valid for your task, ask for a list. Check the returned
calls against your application's requirements before executing them.

## Choose a collection format

- Use [list extraction](lists.md) when one schema with an array describes
  the whole answer.
- Use [`create_iterable`](iterable.md) to stream records as they finish.
- Use [batch processing](batch.md) for many independent requests.
