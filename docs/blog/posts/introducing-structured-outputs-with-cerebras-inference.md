---
authors:
  - ivanleomk
  - sarahchieng
categories:
  - API Development
  - Pydantic
  - Performance Optimization
comments: true
date: 2024-10-15
description:
  Learn how to use Cerebras Inference for structured outputs, faster model
  inference, and seamless integration with Pydantic models.
draft: false
slug: introducing-structured-outputs-with-cerebras-inference
tags:
  - Cerebras Inference
  - Pydantic
  - API Integration
  - Fast Inference
  - Structured Outputs
---

# Introducing structured outputs with Cerebras Inference

The `cerebras/` prefix selects the native Cerebras client. You can
ask for one validated record or stream records as they arrive.

<!-- more -->

*Revised for [Instructor 2.0](../../concepts/migration.md) in December 2026.*

## Basic usage

Install `instructor[cerebras-cloud-sdk]` and set `CEREBRAS_API_KEY`
with a key from [Cerebras](https://cloud.cerebras.ai/).

```python
import instructor
from pydantic import BaseModel


class Person(BaseModel):
    name: str
    age: int


client = instructor.from_provider("cerebras/gpt-oss-120b")
person = client.create(
    messages=[{"role": "user", "content": "John Smith is 29 years old."}],
    response_model=Person,
)
print(person)
```

The client uses tool calling by default. To wrap a configured
`Cerebras` or `AsyncCerebras` client, use `instructor.from_cerebras`.

## Streaming

Use `create_partial` for snapshots of a record and `create_iterable`
for a stream of complete records. The [Cerebras guide](../../integrations/cerebras.md#streaming-support)
shows both with `instructor.Mode.MD_JSON` to stream JSON text.
