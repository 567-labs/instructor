---
title: Using TypedDicts with Instructor
description: Extract typed fields with optional keys, constraints, and dictionary access.
---

# TypedDicts

Use a `TypedDict` as your response model to describe the keys you expect.
Instructor validates the fields with Pydantic. The result supports dictionary
reads, including `[]`, `get()`, and `in`.

Install `instructor[openai]` and set `OPENAI_API_KEY` to run this example.

```python
from typing_extensions import NotRequired, ReadOnly, TypedDict

import instructor


class User(TypedDict):
    name: str
    age: NotRequired[ReadOnly[int]]


client = instructor.from_provider("openai/gpt-6-luna")
user = client.create(
    response_model=User,
    messages=[{"role": "user", "content": "Timothy is 32 years old."}],
)
print(user["name"], user.get("age"))
```

`Required` and `NotRequired` control whether a key must be present.
`Annotated` field constraints still apply. `ReadOnly` guides static type
checkers. The underlying Pydantic fields retain their normal mutation rules.

## Reading results in 2.0

Iteration still yields Pydantic field-value pairs. Regular fields are also
available as attributes. A field named `get`, `keys`, `items`, or `values`
keeps its attribute name. When your record defines a field named `get`,
use `key in user` and `user[key]` for optional lookups.

Use brackets for keys that start with an underscore or match a model method
such as `schema`. An omitted key raises `KeyError`. To get a plain dictionary
with the original keys and no omitted fields, use
`user.model_dump(round_trip=True)`. This also serializes nested model values.
