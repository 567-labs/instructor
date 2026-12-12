---
title: Nested Structure Extraction with Instructor
description: Learn how to extract complex nested data structures from LLMs using hierarchical Pydantic models.
---

# Simple Nested Structure

This guide explains how to extract nested structured data using Instructor. Nested structures allow you to represent complex, hierarchical data relationships.

[Install the OpenAI extra](../getting_started/installation.md) and set `OPENAI_API_KEY` to try the requests. Later examples reuse the client from the first example.

## Understanding Nested Structures

Nested structures are objects that contain other objects as fields. They're useful for representing:

1. Parent-child relationships
2. Complex entities with sub-components
3. Hierarchical data
4. Related data that belongs together

## Basic Nested Structure Example

Here's a simple example of extracting a nested structure:

```python
from pydantic import BaseModel
import instructor

# Initialize the client
client = instructor.from_provider("openai/gpt-6-luna")


# Define nested models
class Address(BaseModel):
    street: str
    city: str
    state: str
    zip_code: str


class Person(BaseModel):
    name: str
    age: int
    address: Address  # Nested structure


# Extract the nested data
response = client.create(
    messages=[
        {
            "role": "user",
            "content": """
        John Smith is 35 years old.
        He lives at 123 Main Street, Boston, MA 02108.
        """,
        }
    ],
    response_model=Person,
)

# Access the nested data
print(f"Name: {response.name}")
print(f"Age: {response.age}")
print(
    f"Address: {response.address.street}, {response.address.city}, "
    f"{response.address.state} {response.address.zip_code}"
)
```

## Multiple Levels of Nesting

Extend the `Person` above with work and contact details. Its address stays required.

```python
from pydantic import BaseModel


class EmployeeDetails(BaseModel):
    department: str
    position: str
    start_date: str


class ContactInfo(BaseModel):
    phone: str
    email: str


class Employee(Person):
    contact: ContactInfo
    employment: EmployeeDetails | None = None


# Extract deeply nested data
response = client.create(
    messages=[
        {
            "role": "user",
            "content": """
        Employee Profile:
        Name: Jane Doe
        Age: 32
        Phone: (555) 123-4567
        Email: jane.doe@example.com
        Address: 456 Oak Avenue, Chicago, IL 60601
        Department: Engineering
        Position: Senior Developer
        Start Date: 2021-03-15
        """,
        }
    ],
    response_model=Employee,
)
```

## Nested Lists

A company can contain a list of these employees. The address, contact and
employment details are nested inside each record.

```python
class Company(BaseModel):
    name: str
    employees: list[Employee]
```

See [nested lists](list_extraction.md#nested-lists) for a complete request.

## Handling Optional Nested Fields

`employment: EmployeeDetails | None = None` allows the entire record to be
absent. When the record is present, Pydantic checks every required field
inside it. See [optional fields](optional_fields.md) for more examples.

## Nested Structure Validation

Put a rule on the smallest model with the data it needs. For example, a
rule for an email address belongs on `ContactInfo`. A rule that compares
an email to the employee's name belongs on `Employee`. See [field validation](field_validation.md)
and [model validation](../../concepts/validation.md).

## Working with Recursive Structures

A comment can contain replies of its own type. Pydantic resolves the
self-reference when it builds the schema. Use a provider and mode that
support recursive schemas.

```python
from pydantic import BaseModel, Field


class Comment(BaseModel):
    text: str
    author: str
    replies: list["Comment"] = Field(default_factory=list)
```

## Real-world Example: Organization Structure

The [recursive schema example](../../examples/recursive.md) extracts departments,
teams and projects. It also shows how to limit the depth of the tree.

## Related Resources

- [Simple Object Extraction](./simple_object.md) - Extracting basic objects
- [List Extraction](./list_extraction.md) - Working with lists of objects
- [Optional Fields](./optional_fields.md) - Handling optional data
- [Recursive Structures](../../examples/recursive.md) - Building more complex hierarchies
- [Field Validation](./field_validation.md) - Adding validation to your fields
