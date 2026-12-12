---
title: Check the total on a receipt image
description: Extract items from a receipt and check their sum using decimal arithmetic.
---

# Extracting receipt data

The model reads the image. Your code checks the arithmetic using
[decimal prices](using_decimals.md). A matching total cannot verify that
the model read each item correctly.

## Defining the item and receipt classes

This example assumes a single currency with two decimal places, whole
quantities and nonnegative prices. The total must equal the sum of the line
items. If receipts include tax, tips or discounts, model them separately
and include them in the calculation.

## Validating the total amount

A decimal unit price of `0.10` times three is exactly `0.30`. A different
total triggers a validation error. Instructor can then ask the model to
read the receipt again under your [retry policy](../concepts/retrying.md).

## Extracting receipt data from images

Install `instructor[openai]` and set `OPENAI_API_KEY`. Use a receipt
image URL the provider can access and that you have permission to share.

```python
from decimal import Decimal
from typing import Annotated

import instructor
from pydantic import BaseModel, Field, model_validator

Amount = Annotated[Decimal, Field(ge=0, decimal_places=2)]


class Item(BaseModel):
    name: str
    price: Amount
    quantity: int = Field(ge=1)


class Receipt(BaseModel):
    items: list[Item]
    total: Amount

    @model_validator(mode="after")
    def check_total(self) -> "Receipt":
        subtotal = sum(item.price * item.quantity for item in self.items)
        if self.total != subtotal:
            raise ValueError(f"Total {self.total} differs from item sum {subtotal}")
        return self


def extract(url: str) -> Receipt:
    client = instructor.from_provider("openai/gpt-6-luna")
    return client.create(
        response_model=Receipt,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": url}},
                    {
                        "type": "text",
                        "text": (
                            "Read the items, unit prices, quantities and printed total. "
                            "Return amounts as decimal strings without currency symbols."
                        ),
                    },
                ],
            }
        ],
    )


if __name__ == "__main__":
    print(extract(input("Receipt image URL: ")).model_dump_json())
```

## Practical examples

Try validating this JSON locally with `Receipt.model_validate_json(...)`.
Changing the total to `"0.31"` should fail.

```json
{
  "items": [{"name": "Stamp", "price": "0.10", "quantity": 3}],
  "total": "0.30"
}
```
