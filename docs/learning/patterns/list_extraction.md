---
title: List Extraction from LLMs Tutorial
description: Master extracting multiple structured objects from language models using Instructor with type-safe list validation.
---

# List Extraction Tutorial: Extract Multiple Objects from LLMs

[Install the OpenAI extra](../getting_started/installation.md) and set `OPENAI_API_KEY` to try the requests. Later examples reuse the client from the first example.

## Basic List Extraction

Give each record a type, then declare a list of those records as a field.

```python
from pydantic import BaseModel, Field
import instructor

# Initialize the client
client = instructor.from_provider("openai/gpt-6-luna")


# Define a single item model
class Person(BaseModel):
    name: str = Field(..., description="The person's full name")
    age: int = Field(..., description="The person's age in years")


# Define a wrapper model for the list
class PeopleList(BaseModel):
    people: list[Person]


messages: list[instructor.Message] = [
    {"role": "user", "content": "John Smith is 35. Mary Johnson is 28."}
]
response = client.create(response_model=PeopleList, messages=messages)
for person in response.people:
    print(person.name, person.age)
```

## Direct List Extraction

For the same input, `list[Person]` returns the list directly. Keep the
wrapper when you need extra fields or a validator for the whole collection.

```python
people = client.create(response_model=list[Person], messages=messages)
for person in people:
    print(person.name, person.age)
```

## Nested Lists

You can extract nested lists by combining list types:

```python
from pydantic import BaseModel


class Author(BaseModel):
    name: str
    nationality: str


class Book(BaseModel):
    title: str
    authors: list[Author]  # Nested list of authors
    publication_year: int


# Extract data with nested lists
books = client.create(
    messages=[
        {
            "role": "user",
            "content": """
        Book 1: "Good Omens" (1990)
        Authors: Terry Pratchett (British), Neil Gaiman (British)

        Book 2: "The Talisman" (1984)
        Authors: Stephen King (American), Peter Straub (American)
        """,
        }
    ],
    response_model=list[Book],
)

# Access the nested data
for book in books:
    author_names = ", ".join(author.name for author in book.authors)
    print(f"{book.title} ({book.publication_year}) by {author_names}")
```

## Using Streaming with Lists

Reuse `messages` from the first example. Pass the item type to [stream validated records](../streaming/lists.md).

```python
for person in client.create_iterable(response_model=Person, messages=messages):
    print(person.name, person.age)
```

## List Validation

You can add validation for both individual items and the entire list:

```python
from pydantic import BaseModel, Field, model_validator


class Product(BaseModel):
    name: str
    price: float = Field(gt=0)


class ProductList(BaseModel):
    products: list[Product] = Field(min_length=1)

    @model_validator(mode='after')
    def validate_unique_names(self):
        names = [p.name for p in self.products]
        if len(names) != len(set(names)):
            raise ValueError("All product names must be unique")
        return self


# Extract list with validation
response = client.create(
    messages=[
        {
            "role": "user",
            "content": "List of products: Headphones ($50), Speakers ($80), Earbuds ($30)",
        }
    ],
    response_model=ProductList,
)
```

For more on validation, see [Field Validation](./field_validation.md) and [Validation Basics](../validation/basics.md).

## List Constraints

`min_length=1` on `products` rejects empty lists. To require two to ten
items, use `Field(min_length=2, max_length=10)`.

## Real-world Example: Task Extraction

See [action item extraction](../../examples/action_items.md) for a meeting
transcript that yields tickets with priorities, assignees and nested subtasks.

## Related Resources

- [Simple Object Extraction](./simple_object.md) - Extracting single objects
- [Nested Structure](./nested_structure.md) - Working with complex nested data
- [Streaming Lists](../streaming/lists.md) - Streaming list results
- [Lists and Arrays](../../concepts/lists.md) - Concepts related to list extraction

## Next Steps

- Learn about [Nested Structure](./nested_structure.md) for complex data
- Explore [Streaming Lists](../streaming/lists.md) for handling large lists
- Check out [Field Validation](./field_validation.md) for validation techniques
