---
authors:
- ivanleomk
categories:
- OpenAI
comments: true
date: 2024-08-20
description: Combine OpenAI Structured Outputs with application validation, streaming and explicit retry limits.
draft: false
slug: should-i-be-using-structured-outputs
tags:
- OpenAI
- Structured Outputs
- Pydantic
- Data Validation
- LLM Techniques
---

# Should I be using Structured Outputs?

OpenAI's [Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs)
can enforce a supported JSON schema during generation. Instructor
builds the schema from a Python type and validates the data locally.
These steps solve different problems.

<!-- more -->

*Revised for [Instructor 2.0](../../concepts/migration.md) in December 2026.*

## Validation and retries

Suppose you extract a price and quantity from a receipt. A schema
can describe those fields. Computing their product and comparing
it to a printed total is an application rule. A
[receipt validator](../../examples/extracting_receipts.md) can send
a mismatch back for correction.

You can also compare the response with data that stays in your
application. Here, the validator accepts only an ID from the supplied
set. The model receives the message but never needs the full set of
IDs to copy one identifier.

```python
import instructor
from pydantic import BaseModel, ValidationInfo, field_validator


class Record(BaseModel):
    code: str

    @field_validator("code")
    @classmethod
    def check_code(cls, value: str, info: ValidationInfo) -> str:
        if not info.context or value not in info.context["allowed"]:
            raise ValueError("Copy the item code exactly as written")
        return value


client = instructor.from_provider("openai/gpt-6.2-sol")
record = client.responses.create(
    input="Please replace item AB-15.",
    response_model=Record,
    context={"allowed": {"AB-15", "CD-18"}},
    max_retries=1,
    store=False,
)
print(record.code)
```

Install `instructor[openai]` and set `OPENAI_API_KEY` to run the
example. Here `max_retries=1` allows one additional validation attempt.
The SDK has its own transport retry policy. Keep sensitive data out
of error messages because retry feedback can be sent to the model.

## Streaming

Use [partial snapshots](../../concepts/partial.md) for a preview or
[stream individual records](../../concepts/iterable.md) when you need
validated items. If the provider refuses a request or runs out of
output tokens, handle the error before accepting any partial result.

## Choosing a provider

Provider APIs accept different subsets of JSON Schema. The
[Responses guide](../../integrations/openai-responses.md) explains when
Instructor asks for structured text or a named function.
See the [mode reference](../../modes-comparison.md) before switching
providers or setting a mode explicitly.
