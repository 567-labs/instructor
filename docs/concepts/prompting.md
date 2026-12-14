---
title: Write prompts for structured extraction
description: Use Python types to express known constraints, ask for evidence where it matters and avoid unnecessary output.
---

# Write prompts for structured extraction

Put the task and source material in the messages. Put field names,
types, allowed values and constraints in the response model.
Instructor supplies the schema in the [selected mode](../modes-comparison.md).
You usually don't need to repeat the schema in the prompt.

## Literals

Use `Literal` for a short set of labels or an [enum](enums.md)
if other parts of your application reuse those labels. Give the
model a valid way to handle missing evidence.

```python
from typing import Literal

from pydantic import BaseModel, Field


class Ticket(BaseModel):
    topic: Literal["billing", "shipping", "other"]
    order_id: str | None = Field(
        default=None, description="Exact order ID if the customer supplied one"
    )
```

Here, `"other"` means the issue falls outside the two named topics.
A null `order_id` means the input didn't supply an ID. If the
entire record may be absent, use [`Ticket | None`](maybe.md).

## Ask for evidence when you need it {#chain-of-thought}

For an auditable answer, request a short quote or source ID and
[check that it exists](reask_validation.md#using-context-for-dynamic-validation).
A plausible explanation alone cannot establish that the answer is
correct. Leave out explanation fields your application won't use.

## Handle arbitrary properties

When the provider requires fixed field names, use a list of key/value
records for variable attributes. Describe the data you expect and use
Pydantic constraints for bounds.

```python
from pydantic import BaseModel, Field


class Property(BaseModel):
    key: str
    value: str


class Product(BaseModel):
    name: str
    properties: list[Property] = Field(
        max_length=5, description="Up to five specifications stated in the catalog"
    )
```

If you know the names ahead of time, define those fields directly.
A field description guides the model. Constraints and validators
enforce the checks when the response arrives.

## Defining relationships between entities

When several records refer to one another, ask for stable IDs.
Check that referenced IDs exist and resolve names in Python. This
avoids repeated names and inconsistent spellings in the response.

See [entity resolution](../examples/entity_resolution.md) for a
worked example. For a known set of categories and scores, consider
[Decisions](decisions.md).

## Reusing components with different contexts

Use a nested model for repeated structures. A description on each
field can distinguish its role without duplicating the type.

```python
from datetime import date

from pydantic import BaseModel, Field


class DateRange(BaseModel):
    start: date
    end: date


class Booking(BaseModel):
    reservation: DateRange = Field(description="Dates the reservation covers")
    free_cancellation: DateRange | None = None
```

Use a [model validator](validation.md#custom-validators) for rules
that relate fields, such as requiring `end >= start`.

## Keep requests small

- Reuse stable instructions and place changing inputs last when
  [provider prompt caching](prompt_caching.md) is available.
- When a rule can be checked or a value computed locally, keep that
  work in Python. Check how often custom validators cause retries.
- Compare accuracy and [token usage](usage.md) on representative
  inputs before adding more instructions or examples.
