---
authors:
- jxnl
categories:
- Validation
- Pydantic
- LLMs
comments: true
date: 2025-05-20
description: Learn how semantic validation with LLMs can ensure your structured outputs meet complex, subjective, and contextual criteria beyond what traditional rule-based validation can achieve.
draft: false
tags:
- Semantic Validation
- Structured Outputs
- LLM Validator
- Pydantic
- Data Quality
---

# Understanding Semantic Validation with Structured Outputs

Consider a product page for a 750 ml bottle. The capacity has to
match the catalog, and the description should sound matter-of-fact.
These requirements need different checks.

<!-- more -->

*Revised for [Instructor 2.0](../../concepts/migration.md) in December 2026.*

## Beyond rule-based validation

A [field validator](../../concepts/validation.md) can compare a
quantity and unit with a catalog entry. Use a model judgment for
criteria such as tone that you cannot express precisely in Python.

## What is semantic validation?

`llm_validator` sends the rule and one candidate value to a model.
A positive judgment keeps the original text. By default, a negative
judgment raises a validation error. The validator only sees the rule
and value you give it. It cannot verify an unseen catalog entry.

## Real-world examples

### Tone and style enforcement

Install `instructor[openai]` and set `OPENAI_API_KEY`. This example
checks a proposed description directly. The length check runs before
the model call.

```python
from typing import Annotated

import instructor
from pydantic import AfterValidator, BaseModel, Field

client = instructor.from_provider("openai/gpt-6-luna")
check_style = instructor.llm_validator(
    "Use a neutral tone and avoid sales slogans.", client=client
)


class ProductDescription(BaseModel):
    text: Annotated[
        str, Field(min_length=10, max_length=400), AfterValidator(check_style)
    ]


item = ProductDescription(text="A steel bottle with a screw cap.")
print(item.text)
```

A direct construction that fails validation raises Pydantic's
`ValidationError`. Test with examples of acceptable and unacceptable
descriptions before relying on the judgment.

### Fact-checking

Check product claims with [source IDs and quotations](../../examples/product_fact_provenance.md).
A matching quote tells you where the words occur. Check whether it
supports the full claim. Use a [model validator](../../concepts/validation.md)
to compare multiple fields or look up a value in `info.context`.

### Content moderation

See the [moderation example](../../examples/moderation.md) if you need
a provider's moderation categories. A subjective style check is
insufficient for legal, safety or compliance decisions.

## Self-healing with retries

When you use the schema as `response_model`, the outer request can
ask for a revised answer. See [retrying a support reply](../../examples/self_critique.md)
for a worked example. By default, the validator leaves any revision
to the outer request. If you enable `allow_override`, check the proposed
replacement against your exact constraints again.

## Performance and cost considerations

Each value that reaches the semantic validator adds a provider request,
including on retries. The validator sends the rule and field value to
your configured provider. Apply it only where that disclosure and cost
are acceptable. See [semantic validation](../../concepts/semantic_validation.md)
for model selection and retry behavior.
