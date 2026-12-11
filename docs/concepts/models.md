---
title: Response models
description: Use Pydantic types, constraints and field descriptions to specify and validate an extraction.
---

# Response model

`response_model` is the Python type you want back. The separate `model`
option identifies the language model. With
[`from_provider`](from_provider.md), you can set the language model once
when you create the client.

## Prompting

Instructor translates the schema into the format used by the selected
[mode](../modes-comparison.md). Use short field descriptions for rules the
type alone cannot express. Enforce constraints locally with Pydantic.

```python
import instructor
from pydantic import BaseModel, Field


class User(BaseModel):
    name: str
    age: int = Field(ge=0, description="Age in whole years")
    email: str | None = Field(default=None, description="Email if explicitly stated")


client = instructor.from_provider("openai/gpt-6-luna")
user = client.create(
    response_model=User,
    messages=[{"role": "user", "content": "John is 30 years old."}],
)
print(user.name, user.age)
```

A type checker can infer `User` from `response_model=User`. Pydantic
rejects a negative age. The [retry policy](retrying.md) determines whether
Instructor asks the model to correct it.

## Optional values

In Pydantic, `email: str | None` requires the field and allows a null
value. Adding `= None` also allows it to be omitted. Providers with strict
schema requirements may require an explicit JSON `null` on the wire.

Use [`SkipJsonSchema`](fields.md#omitting-fields-from-schema-sent-to-the-language-model)
to leave a field out of the generated schema. Give it a default or another
source of data if it is required locally.

## Dynamic model creation

If your fields depend on application configuration, build a model with
Pydantic's [`create_model`](https://docs.pydantic.dev/latest/concepts/models/#dynamic-model-creation).
Use trusted field definitions. Reuse the resulting class across requests so
Instructor can reuse the prepared schema.

```python
from pydantic import Field, create_model

Address = create_model(
    "Address",
    street=(str, ...),
    postal_code=(str, Field(description="Preserve leading zeros")),
)
address = Address.model_validate({"street": "Beacon St", "postal_code": "02108"})
assert address.model_dump()["postal_code"] == "02108"
```

Pass `response_model=Address` to extract that schema. When the shape is
fixed, a class declaration gives type checkers more information about the
returned fields.

## Adding behavior

Methods on the validated model run in your application. For example, compute
a label from existing fields locally and keep it out of the requested schema.

```python
from typing import Literal

from pydantic import BaseModel


class SearchQuery(BaseModel):
    query: str
    kind: Literal["web", "image", "video"]

    def label(self) -> str:
        return f"{self.kind} search for {self.query}"


query = SearchQuery(query="cats", kind="image")
assert query.label() == "image search for cats"
```

## See also

- [Return types](types.md), including primitives and lists
- [Field configuration](fields.md) and [validation](validation.md)
- [Response models tutorial](../learning/getting_started/response_models.md)
- [Nested records](../learning/patterns/nested_structure.md) and [optional fields](../learning/patterns/optional_fields.md)
