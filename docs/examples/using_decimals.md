---
title: Working with Decimal Types in Instructor
description: Learn how to use Python Decimal types for precise financial calculations and numeric data extraction with Instructor.
---

## See Also

- [Types](../concepts/types.md) - Working with different data types
- [Fields](../concepts/fields.md) - Customizing field validation
- [Field Validation](../learning/patterns/field_validation.md) - Field-level validation patterns
- [Validation](../concepts/validation.md) - Core validation concepts

# Using Decimals

Extract precise decimal values for financial calculations using Python's `Decimal` type.

```python
from decimal import Decimal
from pydantic import BaseModel
import instructor


class Receipt(BaseModel):
    item: str
    price: Decimal


client = instructor.from_provider("openai/gpt-6-luna")

receipt = client.create(
    messages=[{"role": "user", "content": "Coffee costs $4.99"}],
    response_model=Receipt,
)

print(f"Item: {receipt.item}")
print(f"Price: {receipt.price}")  # Price: 4.99
print(f"Type: {type(receipt.price)}")  # <class 'decimal.Decimal'>
```

Pydantic converts numeric strings such as `"4.99"` to `Decimal` without a custom validator. Invalid strings such as `"$4.99"` raise a `ValidationError`, which Instructor can use to [retry the extraction](../concepts/retrying.md). Calling `Decimal()` directly in a validator would instead raise `decimal.InvalidOperation` for these inputs, bypassing validation retries.
