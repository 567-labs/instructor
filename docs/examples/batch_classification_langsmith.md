---
title: Trace concurrent classifications with LangSmith
description: Keep the traced OpenAI client when binding Instructor and limit concurrent requests.
---

# Trace concurrent classifications with LangSmith

Install `uv add "instructor[openai]" langsmith`. Set `OPENAI_API_KEY` for
model requests. To send traces to LangSmith, configure `LANGSMITH_API_KEY`
and `LANGSMITH_TRACING=true`. Traces can contain prompts and responses.
Use data you have permission to share.

Wrap the async SDK client once, then give that same client to Instructor.
This keeps the tracing hooks on each request. The semaphore limits concurrency
and `asyncio.gather` returns the results in input order.

```python
import asyncio
from typing import Literal

import instructor
from langsmith.wrappers import wrap_openai
from openai import AsyncOpenAI
from pydantic import BaseModel


class Labels(BaseModel):
    topics: list[Literal["contact", "calendar", "email", "document", "other"]]


async def classify(questions: list[str]) -> list[Labels]:
    limit = asyncio.Semaphore(5)
    async with AsyncOpenAI() as sdk:
        client = instructor.from_openai(wrap_openai(sdk), model="gpt-6-luna")

        async def one(question: str) -> Labels:
            async with limit:
                return await client.create(
                    response_model=Labels,
                    messages=[{"role": "user", "content": question}],
                )

        return await asyncio.gather(*(one(question) for question in questions))


if __name__ == "__main__":
    questions = ["Find the booking email.", "When is the review meeting?"]
    results = asyncio.run(classify(questions))
    for question, result in zip(questions, results, strict=True):
        print(question, result.topics)
```

These are individual requests. For deferred jobs, use the
[batch API](../concepts/batch.md). For retry configuration, see
[retrying failed requests](../concepts/retrying.md).
