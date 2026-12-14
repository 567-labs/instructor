---
title: Trace Instructor requests with Langfuse
description: Wrap an instrumented OpenAI client and record a bounded feedback score for each response.
---

# Observability and tracing with Langfuse

Use the [Langfuse OpenAI integration](https://langfuse.com/docs/integrations/openai)
to instrument SDK requests. Pass that same SDK client to
`instructor.from_openai` so the tracing hooks stay active.

## Setup

Install `instructor[openai]` and `langfuse`. Set `OPENAI_API_KEY`,
`LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_BASE_URL`
for your project. Traces can include both prompts and responses.
Only send data you have permission to share.

## Example

Use an async client to classify feedback and capture a relevance score.
The response schema bounds the score to the interval from 0 to 1.
Check its meaning against human ratings before using it as a metric.

```python
import asyncio
from typing import Literal

import instructor
from langfuse import get_client, observe
from langfuse.openai import AsyncOpenAI
from pydantic import BaseModel, Field


class Feedback(BaseModel):
    category: Literal["praise", "bug", "suggestion", "question"]
    relevance: float = Field(ge=0, le=1, description="Relevance to checkout usability")


@observe()
async def classify(text: str) -> Feedback:
    async with AsyncOpenAI() as sdk:
        client = instructor.from_openai(sdk, model="gpt-6-luna")
        result = await client.create(
            response_model=Feedback,
            messages=[{"role": "user", "content": text}],
        )
    trace = get_client()
    if trace_id := trace.get_current_trace_id():
        trace.create_score(
            trace_id=trace_id,
            observation_id=trace.get_current_observation_id(),
            name="checkout-relevance",
            value=result.relevance,
        )
    return result


if __name__ == "__main__":
    try:
        print(asyncio.run(classify("The Pay button never activates.")))
    finally:
        get_client().flush()
```

For synchronous code, import `OpenAI` from `langfuse.openai`, use
`with OpenAI() as sdk` and call `client.create` without `await`.
For a service that processes many inputs, create and wrap the SDK
once at startup. See [concurrent classification](batch_classification_langsmith.md)
for an example of a shared client and a concurrency limit.
