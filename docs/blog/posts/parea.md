---
authors:
  - jxnl
  - joschkabraun
categories:
  - LLM Observability
comments: true
date: 2024-07-17
description: Preserve Parea instrumentation on a caller-owned client and keep link selection local.
draft: false
tags:
  - Parea
  - OpenAI
  - LLM
  - instructor
  - validation
---

# Observing and Testing Instructor with Parea

When an SDK is already instrumented, pass that instance to Instructor.
This keeps the calls in the same trace. Review what your observability
service collects before sending prompts or responses.

<!-- more -->

*Revised for [Instructor 2.0](../../concepts/migration.md) in December 2026.*

## Example of choosing documentation links

Install `instructor[openai]` and [the Parea SDK](https://github.com/parea-ai/parea-sdk-py).
Configure `PAREA_API_KEY` and `OPENAI_API_KEY`. The model picks a topic
and the application supplies its URL from a fixed list. Validation
never needs to fetch an untrusted, generated URL.

```python
import os
from typing import Literal

import instructor
from openai import OpenAI
from parea import Parea
from pydantic import BaseModel


class Guidance(BaseModel):
    topic: Literal["setup", "retries", "other"]


links = {
    "setup": "https://python.useinstructor.com/installation/",
    "retries": "https://python.useinstructor.com/concepts/retrying/",
    "other": "https://python.useinstructor.com/",
}
tracing = Parea(api_key=os.environ["PAREA_API_KEY"])
with OpenAI() as sdk:
    tracing.wrap_openai_client(sdk)
    client = instructor.from_openai(sdk, model="gpt-6-luna")
    result = client.create(
        response_model=Guidance,
        messages=[{"role": "user", "content": "How do I limit retries?"}],
    )
    print(links[result.topic])
```

## Validation error tracking

A successful extraction may have taken more than one attempt. Compare
the number of provider calls in a trace with the number of records
returned. Check which fields failed before increasing the retry limit.
These screenshots show the earlier email example.

![Parea trace with a validation error](./img/parea/trace.png)
![Validation error counts](./img/parea/validation-error-chart.png)

## Review responses

A topic can satisfy the schema and still be the wrong topic. Sample
responses for review and use mistakes to improve the category descriptions.

![Form for reviewing a response](img/parea/form-mode.gif)
