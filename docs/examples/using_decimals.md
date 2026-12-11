---
title: Extract prices as decimals
description: Keep the precision of quoted prices and let Pydantic report invalid values to Instructor.
---

# Using decimals

Declare the field as `Decimal`. Pydantic accepts decimal strings and
preserves their precision, including trailing zeros. Ask for the digits
without a currency symbol.

Install `instructor[openai]` and set `OPENAI_API_KEY` to run the example.

```python
from decimal import Decimal

import instructor
from pydantic import BaseModel


class Receipt(BaseModel):
    item: str
    price: Decimal


if __name__ == "__main__":
    client = instructor.from_provider("openai/gpt-6-luna")
    receipt = client.create(
        response_model=Receipt,
        messages=[
            {
                "role": "user",
                "content": "Coffee costs $4.99. Return the price as a decimal string.",
            }
        ],
    )
    print(receipt.price)  # 4.99
```

For example, the JSON string `"4.9900"` becomes `Decimal("4.9900")`.
A string like `"$4.99"` raises a Pydantic `ValidationError`, so Instructor
can [retry](../concepts/retrying.md) with feedback. Manually calling
`Decimal(value)` in a validator can raise `decimal.InvalidOperation`
before Pydantic can report the field error.

## See also

- [Check a receipt total](extracting_receipts.md)
- [Field constraints](../concepts/fields.md)
