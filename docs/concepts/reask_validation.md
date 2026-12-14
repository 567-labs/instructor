---
title: Validation and reasking
description: Send helpful corrections after a validation failure and choose how much detail the provider sees.
---

# Validation and reasking

When an answer fails validation, Instructor can send the provider a
correction and ask for a new answer. Use this when the model needs to
choose a different value. If an answer just needs a deterministic change
such as trimming whitespace, do it in a Pydantic validator and save the
extra request.

## Using context for dynamic validation

A quotation should appear in the source text. Pass the text to both the
prompt and the validator through `context`. This example uses
`instructor[openai,templates]` and `OPENAI_API_KEY`.

```python
import instructor
from pydantic import BaseModel, Field, ValidationInfo, field_validator


class Evidence(BaseModel):
    quote: str = Field(description="An exact quote from the source")

    @field_validator("quote")
    @classmethod
    def in_source(cls, quote: str, info: ValidationInfo) -> str:
        source = (info.context or {}).get("source", "")
        if not quote.strip() or quote not in source:
            raise ValueError("Copy the supporting words exactly from the source.")
        return quote


source = "The booking can be cancelled free of charge until Friday."
client = instructor.from_provider("openai/gpt-6-luna", max_retries=0)
evidence = client.create(
    response_model=Evidence,
    messages=[
        {
            "role": "user",
            "content": "Quote the cancellation deadline from this text. {{ source }}",
        }
    ],
    context={"source": source},
    max_retries=1,
)
assert evidence.quote in source
```

The first valid answer returns immediately. If the model paraphrases the
text, the validator rejects it. The call allows one more extraction with
the error message. If that fails too, inspect
[`InstructorRetryException`](error_handling.md#retry-exhausted).
The substring check proves the text appears in the source. It cannot
establish whether the selected words answer the question.

## Shorter corrections

On the shared retry path, pass `validation_feedback="compact"` to
`create()` or `create_with_completion()` to shorten corrections.
Instructor asks for the complete result and lists up to six distinct
problems using top-level fields and built-in Pydantic error codes, such as
`age (missing)`. Keep the default `"full"` when the explanation in your
custom validator matters, as in the quotation example.

Compact feedback omits input values, nested keys, custom messages and URLs
from the correction. The provider may still receive the original assistant
turn and tool arguments. Hooks and failed-attempt records retain the
original exception. Treat these records as sensitive.

## Optimizing token usage

- Use local [field constraints](fields.md) for known formats and ranges.
  [Semantic validation](semantic_validation.md) can make an additional
  model request each time a validator runs.
- Set a [retry limit or token budget](retrying.md#limit-validation-retry-cost).
  An outer retry decorator starts a new extraction and budget.
- To omit error documentation URLs process-wide, set
  `PYDANTIC_ERRORS_INCLUDE_URL=0` before starting your application.
  `instructor.utils.disable_pydantic_error_url()` sets the same environment
  variable. Use compact feedback to change only the correction on a call.

See [exact citations](../examples/exact_citations.md) for a more detailed
verification example and [validation](validation.md) for field and model
validators.
