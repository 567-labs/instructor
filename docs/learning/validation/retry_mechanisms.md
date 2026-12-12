---
title: Validation retries
description: Configure retries in Instructor, send validation feedback to the model, and handle errors when the final attempt fails.
---

# Retry Mechanisms

A validation retry asks the model to correct an answer. Each correction is a new request and can incur a charge.

## How Retries Work

Suppose a price must be greater than zero. If the model returns zero, Pydantic rejects the answer. When another attempt is allowed, Instructor sends the model feedback about the invalid field and checks the next answer against the same rule.

## Basic Retry Example

[Install `instructor[openai]`](../getting_started/installation.md) and set `OPENAI_API_KEY`. This example allows at most two extraction attempts, with one OpenAI request per attempt.

```python
import instructor
from pydantic import BaseModel, Field


class Product(BaseModel):
    name: str = Field(min_length=3)
    price: float = Field(gt=0)


client = instructor.from_provider("openai/gpt-6-luna", max_retries=0)
product = client.create(
    messages=[{"role": "user", "content": "The notebook costs $5."}],
    response_model=Product,
    max_retries=1,
)
print(product.price)
```

If the first answer passes, Instructor returns it immediately.

## Customizing Retry Behavior

### Retry Configuration Options

- On `client.create`, the shared default is **three additional validation attempts**. Set `max_retries=0` to accept the first valid answer or raise on the first failure.
- On `from_provider` for OpenAI and Anthropic, `max_retries` configures the SDK. It limits repeats after eligible HTTP failures such as rate limits.
- On supported non-streaming calls, `token_budget` can stop further corrections based on the usage reported so far.

See the [retry guide](../../concepts/retrying.md) for SDK limits, timeouts, custom Tenacity policies and adapters that bypass the shared validation loop.

## Handling Retry Failures

Wrap the call in a function if you want to inspect failures. Use this in place of the extraction above.

```python
from instructor.core import InstructorRetryException


def extract_product(text: str) -> Product:
    try:
        return client.create(
            response_model=Product,
            messages=[{"role": "user", "content": text}],
            max_retries=1,
        )
    except InstructorRetryException as error:
        print(f"Extraction failed after {error.n_attempts} attempts")
        print(error.total_usage)
        for attempt in error.failed_attempts:
            print(attempt.attempt_number, type(attempt.exception).__name__)
        raise
```

`last_completion` and the individual failed attempts can contain input and response data. Review what your application logs before recording them. See [error handling](../../concepts/error_handling.md) for provider stops and other exceptions.

## Error Messages and Feedback

Use a specific error message in a [custom validator](custom_validators.md), such as `raise ValueError("Use the sale price in USD")`. Full feedback is the default. Set [`validation_feedback="compact"`](../../concepts/reask_validation.md#shorter-corrections) on the call for shorter corrections. Avoid putting private information in validator messages.

## Retry Limitations

Validation can check that a price is positive. It cannot establish that the price came from the text. If prices may be absent, allow `None` and tell the model to return it when no price appears. A refusal or an explicit provider interruption stops the extraction without a validation retry.

## Advanced Retry Pattern: Progressive Validation

After extraction, apply stricter rules locally when only some records need them. For example, check a price limit before displaying the product in a budget collection.

```python
class BudgetProduct(Product):
    price: float = Field(gt=0, le=10)


budget_product = BudgetProduct.model_validate(product.model_dump())
```

This step raises a local Pydantic `ValidationError` if the price is above the limit. It makes no new model request.

## Related Resources

- [Retrying](../../concepts/retrying.md) - Core retry concepts
- [Validation](../../concepts/validation.md) - Main validation documentation
- [Custom Validators](../../concepts/reask_validation.md) - Creating custom validation logic
- [Fallback Strategies](../../concepts/error_handling.md) - Handling persistent validation failures
- [Self Critique](../../examples/self_critique.md) - Example of model self-correction

## Next Steps

- Learn about [Field-level Validation](field_level_validation.md)
- Implement [Custom Validators](custom_validators.md)
