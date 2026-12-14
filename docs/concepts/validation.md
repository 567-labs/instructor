---
title: Validate structured responses
description: Use Pydantic field constraints, cross-field checks and validation context to accept or reject an extraction.
---

# Validate LLM responses with Pydantic {#validation}

Validation checks whether an answer meets the rules in your Python
type. It cannot verify facts you haven't supplied. Use
[validation context](reask_validation.md#using-context-for-dynamic-validation)
to compare an answer with a known source.

## Field validation

Use `Field()` for standard constraints. Pydantic checks them locally
even when the provider accepts only a subset of JSON Schema.

```python
from decimal import Decimal

from pydantic import BaseModel, Field


class Item(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    price: Decimal = Field(ge=0)
    quantity: int = Field(gt=0)


class Order(BaseModel):
    items: list[Item] = Field(min_length=1)
```

Nested records follow the same rules. Here, an order without items or
a line with quantity zero fails validation.

## Custom validators

Use `field_validator` to normalize one value and `model_validator` to
check relationships across fields. Raise `ValueError` with a short,
actionable message. During a [validation retry](reask_validation.md),
the provider may see that message.

```python
from datetime import date

from pydantic import BaseModel, model_validator


class DateRange(BaseModel):
    start: date
    end: date

    @model_validator(mode="after")
    def check_order(self) -> "DateRange":
        if self.end < self.start:
            raise ValueError("The end date must be on or after the start date.")
        return self
```

Pass `response_model=DateRange` to request these fields and apply the
rule. Test validators on known inputs locally. A model's schema
cannot express every check a custom validator performs.

## Pre-validation transformation

To trim strings or standardize case, use a built-in constraint.
This saves a corrective request for deterministic formatting changes.

```python
from typing import Annotated

from pydantic import BaseModel, StringConstraints


class Account(BaseModel):
    username: Annotated[
        str, StringConstraints(strip_whitespace=True, to_lower=True, min_length=1)
    ]


assert Account(username=" Alice ").username == "alice"
```

## Validation flow

- Ordinary extractions return the first validated answer. On failure,
  the [retry policy](retrying.md) determines whether to request a
  correction.
- [Cached answers](caching.md) run through validation again.
- [Streamed records](iterable.md) pass validation before they are
  yielded. [Partial snapshots](partial.md) can contain unvalidated
  fields.

## Async validators

Instructor rejects `@async_field_validator` and `@async_model_validator`
on response models, including nested models, before provider calls and
cache lookups. Synchronous Pydantic validators work with async clients.

For checks that need async I/O, await your own check after extraction
and before using the result. It runs outside Instructor's retry loop.
Apply the check to cached results too.

## Semantic validation

An [LLM validator](semantic_validation.md) can help with judgments such
as whether a ticket summary describes a problem clearly. It can make
another model request each time validation runs. Put inexpensive local
checks first.

## Error handling

The shared retry loop reports exhausted attempts through
`InstructorRetryException`. A refusal or interrupted answer can raise
`IncompleteOutputException`. Learn how to inspect [failed attempts](error_handling.md)
and [limit their cost](retrying.md#limit-validation-retry-cost).
