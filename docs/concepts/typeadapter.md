---
title: Validate the same Python type locally and with Instructor
description: Use a Pydantic TypeAdapter for local data and pass its original type annotation to Instructor.
---

# Reuse a type with TypeAdapter

Pass the Python annotation to `response_model`. For data that you already
have locally, construct a Pydantic `TypeAdapter` from the same annotation.

```python
from typing import Annotated

import instructor
from pydantic import Field, TypeAdapter

Quantity = Annotated[int, Field(gt=0)]
local = TypeAdapter(Quantity)
assert local.validate_json("12") == 12

client = instructor.from_provider("openai/gpt-6-luna")
quantity = client.create(
    response_model=Quantity,
    messages=[{"role": "user", "content": "I ordered twelve notebooks."}],
)
assert isinstance(quantity, int) and quantity > 0
```

Instructor wraps the scalar in a one-field object for the provider,
validates it and returns the integer. Both paths enforce the positive
quantity constraint. Use a [Pydantic model](models.md) for named fields
and see the [supported types](types.md) for collection examples.
