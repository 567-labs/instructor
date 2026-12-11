---
title: Working with Optional Fields in Instructor
description: Learn how to use optional fields in Pydantic models to handle missing or uncertain information from LLM outputs.
---

# Optional Fields

This guide explains how to work with optional fields in your data models. Optional fields allow the model to skip fields when information is unavailable or uncertain.

## Why Use Optional Fields?

Optional fields are useful when:

1. Some information is missing from the input text
2. Certain fields are only relevant in specific contexts
3. The LLM can't confidently extract all fields
4. You want to allow partial success instead of complete failure

## Basic Optional Fields

Write `age: int | None` to accept a null value. Add `= None` to allow the field to be absent as well.

```python
from pydantic import BaseModel


class Person(BaseModel):
    name: str  # Required field
    age: int | None = None  # Optional field with None default
    occupation: str | None = None  # Optional field with None default
```

Here, `name` is required, while `age` and `occupation` are optional and will default to `None` if not found.

## Using Default Values

You can provide meaningful default values for optional fields:

```python
from pydantic import BaseModel, Field


class Product(BaseModel):
    name: str
    price: float
    currency: str = "USD"  # Default value
    in_stock: bool = True  # Default value
    tags: list[str] = Field(default_factory=list)
```

## Optional Fields with Validation

You can add the `Field` class for more control and validation:

```python
from pydantic import BaseModel, Field


class UserProfile(BaseModel):
    username: str
    email: str
    bio: str | None = Field(
        None,  # Default value
        max_length=200,  # Validation applies if present
        description="User's biography, limited to 200 characters",
    )
```

## Optional Nested Structures

Entire nested structures can be optional:

```python
from pydantic import BaseModel


class Address(BaseModel):
    street: str
    city: str
    state: str
    zip_code: str


class Contact(BaseModel):
    email: str
    phone: str | None = None
    address: Address | None = None  # Optional nested structure


class Person(BaseModel):
    name: str
    contact: Contact
```

When using nested optional structures, check if they exist before accessing:

```python
person = Person(name='Sam', contact=Contact(email='sam@example.com'))
if person.contact.address:
    print(f"Address: {person.contact.address.city}")
else:
    print("No address information available")
```

## Missing records {#using-maybe-for-uncertain-fields}

If an entire record can be absent, pass `response_model=Person | None` to `create()`. Describe when the model should return null. A valid null returns Python `None` without a validation retry. Passing `response_model=None` alone disables structured extraction.

If your application relies on the `result`, `message` and `error` fields of `Maybe(Person)`, you can keep that schema. See [handling missing data](../../concepts/maybe.md).

## Handling Optional Values

Check `is None` before using a nullable field. This preserves valid values like zero.

```python
def amount_label(amount: float | None) -> str:
    return "Unknown" if amount is None else f"${amount:.2f}"


assert amount_label(0) == "$0.00"
```

## Validation with Optional Fields

Optional fields can still have validation when they're present:

```python
from pydantic import BaseModel, field_validator
import re


class ContactInfo(BaseModel):
    email: str
    phone: str | None = None

    @field_validator('phone')
    @classmethod
    def validate_phone(cls, v):
        if v is not None and not re.match(r'^\+?[1-9]\d{1,14}$', v):
            raise ValueError("Invalid phone format")
        return v
```

## Related Resources

- [Simple Object Extraction](./simple_object.md) - Extracting basic objects
- [Field Validation](./field_validation.md) - Adding validation to fields
- [Nested Structure](./nested_structure.md) - Working with complex data
- [Missing data](../../concepts/maybe.md) - Nullable results and existing Maybe models

## Next Steps

- Learn about [Field Validation](./field_validation.md)
- Explore [Nested Structure](./nested_structure.md) for complex data
- Check out [Prompt Templates](./prompt_templates.md) for crafting prompts
