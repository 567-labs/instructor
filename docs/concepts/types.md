---
title: Choose a response type
description: Use Python types, Pydantic constraints and collections directly as the return type of an extraction.
---

# Working with types in Instructor

Pass the Python type you want back as `response_model`. A single field
doesn't need a class. A named record is useful when several fields
belong together or share validation rules.

## Simple types

| Response type | Typical use |
| --- | --- |
| `str`, `int`, `float`, `bool` | One value |
| `Literal["billing", "shipping"]` or an [enum](enums.md) | A known set of labels |
| `Annotated[int, Field(ge=0)]` | A value with constraints |
| [Pydantic model](models.md) or [dataclass](maybe.md#frozen-records) | A record with named attributes |
| [TypedDict](typeddicts.md) | A record with named keys |
| [`list[User]`](lists.md) | Several records |
| [Nullable record](maybe.md) | A record that might be absent |
| [Union](unions.md) | One of several record types |

Use `User | None` for a nullable record and `Order | Refund` to
choose between two record types.

## Annotated

The following example returns an integer. The description gives its
units, and Pydantic checks the lower bound.

```python
from typing import Annotated

import instructor
from pydantic import Field

Minutes = Annotated[int, Field(ge=0, description="Duration in whole minutes")]

client = instructor.from_provider("openai/gpt-6-luna")
duration = client.create(
    response_model=Minutes,
    messages=[{"role": "user", "content": "The connection took 7 minutes."}],
)
print(duration)
```

See [TypeAdapter](typeadapter.md) to reuse the same type in local validation.

## What happens behind the scenes?

A provider may require an object at the top level. Instructor wraps a
scalar in a `content` field, validates the response, and returns the
field value. You still work with the declared type. For provider
metadata alongside a scalar, use
[`create_with_completion()`](raw_response.md).

Which schemas a provider accepts depends on the [output mode](../modes-comparison.md).
For example, an endpoint requiring strict object schemas may reject
arbitrary dictionary keys. A list of key/value records can express
the same information with fixed fields.

## Complex types

- Use [unions](unions.md) when the answer can have several shapes.
  Use [parallel tools](parallel.md) to let the model return multiple
  named calls.
- Use [`create_iterable()`](iterable.md) to stream records and
  [`create_partial()`](partial.md) to preview one record.
- For a [Pandas DataFrame](../examples/pandas_df.md), define how the
  generated representation should be converted and validated. For
  images of tables, [validate rows and columns](../examples/tables_from_vision.md)
  before constructing the DataFrame.
