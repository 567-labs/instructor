---
title: Describe and validate fields
description: Add Pydantic field metadata, choose defaults and control which fields appear in schemas or serialized results.
---

# Describe and validate fields

Use [Pydantic's `Field`](https://docs.pydantic.dev/latest/concepts/fields/)
for units, examples, defaults and constraints.

## Default values

`email: str | None` accepts a null value and requires the key.
`email: str | None = None` also permits omission. A provider with
strict schema requirements can require every key on the wire.

Use `default_factory` to compute a fresh default per record. Choose
either `default` or `default_factory` on a field.

## Using Annotated

Name a constrained type when several fields share a rule.

```python
from typing import Annotated

from pydantic import BaseModel, Field

Minutes = Annotated[int, Field(ge=0, description="Duration in whole minutes")]


class Journey(BaseModel):
    walking: Minutes
    driving: Minutes
    transfers: list[str] = Field(default_factory=list)
```

## Exclude

`Field(exclude=True)` leaves a field out of serialized output. It can
still appear in the validation schema that the language model receives.

```python
from pydantic import BaseModel, Field


class Claim(BaseModel):
    text: str
    source: str = Field(exclude=True)


claim = Claim(text="The train runs daily.", source="timetable")
assert "source" in Claim.model_json_schema()["properties"]
assert "source" not in claim.model_dump()
```

If you [cache responses](caching.md), make sure the serialized result
contains everything needed to validate it again. A required field
excluded from serialization can be missing on a cache hit.

## Omitting fields from schema sent to the language model

Use `SkipJsonSchema` to leave a field out of the generated schema.
Give it a local default if you expect the provider to omit it.

```python
from pydantic import BaseModel
from pydantic.json_schema import SkipJsonSchema


class Record(BaseModel):
    title: str
    local_note: SkipJsonSchema[str | None] = None


assert "local_note" not in Record.model_json_schema()["properties"]
```

Omitting a field from the schema does not prevent Pydantic from
accepting that field as input. Keep trusted identifiers and authorization
decisions outside the data supplied by the language model.

## Customizing JSON Schema

`description`, `title`, `examples` and `json_schema_extra` add schema
metadata. Use short descriptions and avoid including secrets or real
customer data. Check `YourModel.model_json_schema()` before sending it.
An adapter can transform the schema to fit its
[output mode](../modes-comparison.md).

See [field aliases](alias.md) to use different names in Python and
in provider responses. See [validation](validation.md) for checks
that involve several fields.
