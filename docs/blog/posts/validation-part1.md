---
authors:
- jxnl
- ivanleomk
categories:
- Pydantic
- Data Validation
- Python
comments: true
date: 2023-10-23
description: Explore dynamic, machine learning-driven validation using Python's Pydantic
  and Instructor to enhance software reliability.
draft: false
tags:
- LLM Validation
- Pydantic
- Python
- Machine Learning
- Software Development
---

# Good LLM Validation is Just Good Validation

A model can return valid JSON and still omit an important detail. You
can put application rules on a Pydantic response model and test them
locally before you ask a provider to produce that model.

<!-- more -->

*Revised for [Instructor 2.0](../../concepts/migration.md) in December 2026.*

## What is Instructor?

Instructor sends a description of the response type to the provider.
When the answer arrives, Pydantic checks it. Instructor can send
validation errors back to the model and ask for a correction.

## Writing more complex validations

### Validating citations from original text

Suppose an answer must include a quote, and the quote must appear
in the source. If the source has no answer, both fields should be
`None`. This rule depends on two fields and the original source.

```python
from pydantic import BaseModel, ValidationInfo, model_validator


class Answer(BaseModel):
    answer: str | None
    quote: str | None

    @model_validator(mode="after")
    def check_support(self, info: ValidationInfo) -> "Answer":
        if self.answer is None and self.quote is None:
            return self
        if not (
            self.answer and self.answer.strip() and self.quote and self.quote.strip()
        ):
            raise ValueError("Provide both an answer and a quote, or return two nulls")
        source = (info.context or {}).get("source", "")
        if self.quote not in source:
            raise ValueError("Copy the quote exactly from the source")
        return self


source = "The evening ferry leaves at 18:00."
example = Answer.model_validate(
    {"answer": "18:00", "quote": "leaves at 18:00"},
    context={"source": source},
)
assert example.answer == "18:00"
```

Try an empty quote or change the departure time in the quote. Both
cases fail locally. Changing just the answer to `"19:00"` passes.
The validator verifies the words in the quote. It cannot tell whether
those words support the answer.

### Choosing a validator

- Use `Field` for constraints such as minimum length or an upper bound.
- Use `field_validator` or `Annotated` for a rule about one field.
- Use `model_validator` for a relationship between fields.

## Putting it all together

Install `instructor[openai,templates]` and set `OPENAI_API_KEY`.
Continue the example above. The template inserts the source in the
prompt. The same context is available to the Pydantic validator.

```python
import instructor

client = instructor.from_provider("openai/gpt-6-luna")
result = client.create(
    response_model=Answer,
    messages=[
        {
            "role": "system",
            "content": (
                "Answer with an exact quote from the source. "
                "Return null for both fields if the answer is absent."
            ),
        },
        {
            "role": "user",
            "content": "When does the evening ferry leave? Source: {{ source }}",
        },
    ],
    context={"source": source},
    max_retries=1,
)
print(result.answer, result.quote)
```

## Error handling and re-asking

Here `max_retries=1` gives the model one additional attempt after a
validation failure. The [SDK retry policy](../../concepts/retrying.md)
is separate. Keep private information out of validation errors that
may be sent to a provider.

### Checking the evidence {#validating-chain-of-thought}

For an answer that requires interpretation, ask for a short piece of
evidence and review it against the source. A [second model judgment](semantic-validation-structured-outputs.md)
can flag doubtful answers. It costs another request and can also make
mistakes. Prefer a local check when you have exact reference data.

## Related documentation

- [Validation context](../../concepts/validation.md)
- [Request corrections after a failure](../../concepts/reask_validation.md)
- [Match quotations to source text](../../examples/exact_citations.md)
- [Check a product claim against a catalog entry](../../examples/product_fact_provenance.md)
