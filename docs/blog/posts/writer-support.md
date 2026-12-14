---
authors:
  - ivanleomk
  - yanomaly
categories:
  - Writer SDK
comments: true
date: 2024-11-19
description: Choose Writer with a provider prefix and validate or stream Palmyra responses.
draft: false
slug: writer-support
tags:
  - Writer
  - Enterprise AI
  - Integrations
---

# Structured outputs with Writer

When this integration launched, the examples used Palmyra X 004. The
[Writer guide](../../integrations/writer.md) now uses Palmyra X6 and
shows both synchronous and asynchronous clients.

<!-- more -->

*Revised for [Instructor 2.0](../../concepts/migration.md) in December 2026.*

## Getting started

Install `instructor[writer]` and set `WRITER_API_KEY`. The `writer/`
prefix selects Writer's SDK. The rest of the string is the model name.

```python
import instructor
from pydantic import BaseModel, Field


class Meeting(BaseModel):
    location: str
    budget: int = Field(ge=0)


client = instructor.from_provider("writer/palmyra-x6")
result = client.create(
    response_model=Meeting,
    messages=[{"role": "user", "content": "The meeting is in Oslo. Budget $500."}],
)
print(result)
```

Use `async_client=True` and await `client.create(...)` in an async
application. For [partial responses](../../concepts/partial.md), use
`create_partial`. An early snapshot may be missing the location or budget.
Use `create` when you need one complete, validated record.
