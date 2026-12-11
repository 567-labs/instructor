---
title: Get structured outputs from Writer
description: Wrap the Writer SDK, validate Palmyra X6 tool calls and stream records with Instructor.
---

# Writer

Install `instructor[writer]` and set `WRITER_API_KEY`. Writer recommends
[Palmyra X6](https://dev.writer.com/home/models) for migrations from X4
and X5. The SDK sends requests directly to Writer.

## Sync example

`Mode.TOOLS` is the default. Instructor declares a function for the
response model and validates the returned arguments.

```python
import instructor
from pydantic import BaseModel


class Customer(BaseModel):
    name: str
    age: int


client = instructor.from_provider("writer/palmyra-x6")
messages = [{"role": "user", "content": "John is 30 years old."}]
customer = client.create(response_model=Customer, messages=messages)
print(customer.name)
```

## Async example

To reuse the model and messages above with an async client, await the request.

```python
import asyncio


async def extract():
    client = instructor.from_provider("writer/palmyra-x6", async_client=True)
    return await client.create(response_model=Customer, messages=messages)


print(asyncio.run(extract()))
```

## Streaming support

Use `create_partial` for snapshots of one record or `create_iterable`
for a stream of complete records. For example, with the sync client above,
an early snapshot can still have an empty name or age.

```python
for snapshot in client.create_partial(response_model=Customer, messages=messages):
    print(snapshot)
```

See [partial responses](../concepts/partial.md) and
[nested response models](../concepts/models.md).
