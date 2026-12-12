---
title: Use a union as a response type
description: Choose among typed results, validate a discriminator, or stream a collection containing multiple record types.
---

# Working with Union Types in Instructor

A union describes one value with several possible types. Use
`A | B` on Python 3.10 and later. Existing annotations using
`typing.Union[A, B]` continue to work.

## Basic Union Types

Give alternatives distinct fields or labels so the model and the
validator can tell them apart.

```python
from typing import Literal

import instructor
from pydantic import BaseModel


class ProductLookup(BaseModel):
    kind: Literal["product"]
    sku: str


class OrderLookup(BaseModel):
    kind: Literal["order"]
    order_id: str


Lookup = ProductLookup | OrderLookup
client = instructor.from_provider("openai/gpt-6-luna")
lookup = client.create(
    response_model=Lookup,
    messages=[{"role": "user", "content": "Look up order A-1047."}],
)

if isinstance(lookup, OrderLookup):
    print(lookup.order_id)
else:
    print(lookup.sku)
```

A type checker can narrow the result in each branch. The model
proposes a lookup. Your application checks access and decides whether
to perform it.

## Discriminated Unions

When several models have similar fields, use a shared tag with
different `Literal` values. Declare a Pydantic discriminator to
select one validator based on the tag.

```python
from typing import Annotated, Literal

from pydantic import BaseModel, Field


class Invoice(BaseModel):
    kind: Literal["invoice"]
    number: str


class Receipt(BaseModel):
    kind: Literal["receipt"]
    number: str


Document = Annotated[Invoice | Receipt, Field(discriminator="kind")]


class Folder(BaseModel):
    documents: list[Document]


folder = Folder.model_validate({"documents": [{"kind": "receipt", "number": "R-123"}]})
assert isinstance(folder.documents[0], Receipt)
```

This example checks the schema locally. When using `response_model=Folder`,
check whether your [provider and mode](../modes-comparison.md) accept
discriminated unions. Inspect `Folder.model_json_schema()` for
`oneOf` and `discriminator`. Some endpoints support a plain union
with `anyOf` but reject those keywords. Keep the distinct literal
labels even if you omit the explicit discriminator.

## Optional Fields

Use `ProductLookup | None` to allow a null answer. For a field on a
model, `value: str | None` means the key is required and can contain
null. Adding `= None` permits omission. See [missing data](maybe.md).

## Streaming with Unions

Choose the shape based on what one provider response should contain.

- `response_model=ProductLookup | OrderLookup` returns one value.
- `response_model=list[ProductLookup | OrderLookup]` returns a collection.
- `client.create_iterable(response_model=ProductLookup | OrderLookup, ...)`
  [streams validated items](iterable.md#asynchronous-usage).
- For [parallel tools](parallel.md), use `Mode.PARALLEL_TOOLS` with
  `response_model=Iterable[ProductLookup | OrderLookup]`. The tool
  name selects the schema for each call.

## Validation Errors

A missing or invalid discriminator fails local validation.
When extracting, the [retry policy](retrying.md) determines whether
Instructor asks for a correction. For streaming results, also handle
[errors during iteration](iterable.md#stopping-iteration-early).
