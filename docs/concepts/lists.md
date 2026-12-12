---
title: Extract a list of records
description: Use list[T] or Iterable[T] to get multiple records from one response, or stream them as they arrive.
---

# Extract a list {#multi-task-and-streaming}

Use `list[User]` for a collection you want to count, index or slice.
Instructor builds the array schema, validates the response and returns
a list of the requested type.

```python
import instructor
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int


client = instructor.from_provider("openai/gpt-6-luna")
users = client.create(
    response_model=list[User],
    messages=[{"role": "user", "content": "John is 30. Mary is 27."}],
)
print([user.name for user in users])
```

## Extracting tasks using Iterable

With a synchronous client, `create(Iterable[User], ...)` returns a
materialized list by default. Import `Iterable` from `collections.abc`. Use
[`create_with_completion()`](raw_response.md#raw-response-with-a-list-response-model)
if you need the validated collection and its provider metadata.

To require at least one entry, add a field constraint on an outer
Pydantic model. Use the same approach when the collection needs a
named field or other metadata.

```python
from pydantic import BaseModel, Field


class Invoice(BaseModel):
    items: list[str] = Field(min_length=1)
    currency: str
```

For several named tools, use [`Mode.PARALLEL_TOOLS`](parallel.md)
with an `Iterable` of the possible argument types.

## Streaming tasks

Use `client.create_iterable(response_model=User, ...)` to process
complete records as they arrive. The lower-level form is
`client.create(response_model=Iterable[User], stream=True, ...)`.
Close the stream when you stop reading and handle
[incomplete output](iterable.md#stopping-iteration-early).

## Asynchronous streaming

Use `async for` directly on `client.create_iterable(...)`. Outside
parallel mode, `await client.create(Iterable[User], ...)` enables streaming
automatically. Use `AsyncIterable[User]` for accurate type inference or
`list[User]` for a materialized list. See the
[async example](iterable.md#asynchronous-usage).
