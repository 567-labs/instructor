---
title: Use field aliases in structured responses
description: Keep the names in a provider's JSON schema separate from Python attributes.
---

# Field aliases

Use `Field(alias=...)` when the required JSON key differs from the Python
attribute. Instructor requests the validation schema, then returns an
instance of your model.

```python
from pydantic import BaseModel, Field
import instructor


class Invoice(BaseModel):
    invoice_id: str = Field(alias="invoiceId")


client = instructor.from_provider("openai/gpt-6-luna")
invoice = client.create(
    response_model=Invoice,
    messages=[{"role": "user", "content": "The invoice number is INV-204."}],
)
print(invoice.invoice_id)
print(invoice.model_dump(by_alias=True))
```

In this example, the schema uses `invoiceId` and Python code reads
`invoice.invoice_id`. To accept several input spellings, use
`validation_alias=AliasChoices(...)`. To choose an output spelling
independently, set `serialization_alias` and dump with `by_alias=True`.

See the [Pydantic alias guide](https://docs.pydantic.dev/latest/concepts/alias/)
and [Instructor's field examples](fields.md).
