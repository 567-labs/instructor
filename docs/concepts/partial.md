---
title: Stream a partial response
description: Preview fields as they arrive, control how often snapshots are built and distinguish incomplete data from a validated result.
---

# Stream one Pydantic model with create_partial {#streaming-partial-responses}

Use `create_partial()` to update a preview while one record arrives.
Each snapshot describes the same object. To receive a sequence of
completed records, use [`create_iterable()`](iterable.md).

## Understanding partial responses

Install `instructor[openai]` and set `OPENAI_API_KEY` for this example.

```python
from contextlib import closing

import instructor
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int


client = instructor.from_provider("openai/gpt-6-luna")
snapshots = client.create_partial(
    response_model=User,
    messages=[{"role": "user", "content": "John is 30 years old."}],
)
with closing(snapshots):
    for user in snapshots:
        print(user.name, user.age)
```

The snapshots depend on how the provider splits the response.

| JSON received so far | Example snapshot |
| --- | --- |
| `{"name":"Jo` | `User(name="Jo", age=None)` |
| `{"name":"John","age":` | `User(name="John", age=None)` |
| `{"name":"John","age":30}` | `User(name="John", age=30)` |

!!! warning "Treat snapshots as previews"

    Missing fields can be `None` or take their defaults. Instructor runs
    the original model's validators when the object is complete. A nested
    object can validate sooner. A stream that stops mid-object can leave
    an incomplete snapshot. A completed object missing a required field
    fails validation. Handle errors around iteration as well as setup.

Single-model Markdown JSON parsing waits until the stream ends to choose
the last complete object or array. It may yield only one snapshot or
select an inner object if the outer one was cut off. For incremental
updates, choose a [supported mode](../modes-comparison.md) that streams
field values.

## Reduce local processing

Pass `snapshot_interval=8` to `create_partial()` to emit the first
nonempty fragment immediately, then build a snapshot after at least eight
more fragments. The shared parser flushes the remaining fragments when the
stream finishes. The default is `1`. Larger intervals reduce parsing
and display updates at the cost of less frequent previews. They leave
provider request counts and token usage unchanged.

After 8,192 characters, both sync and async streams also wait for about
1.6% more text between previews. The last update is always flushed when
the stream ends, a new tool call starts, or the provider reports truncation.
A stream exceeding 1,048,576 characters raises `ValueError`, including
characters waiting for the next preview.

## Defaults during streaming

With Pydantic 2.10 or later, a default factory can depend on validated
fields. Instructor defers that factory until its containing object is
complete.

```python
from pydantic import BaseModel, Field


class Profile(BaseModel):
    email: str
    username: str = Field(default_factory=lambda data: data["email"].split("@")[0])
```

If only `email` is supplied, `username` stays `None` while the object
is incomplete. Ordinary defaults and zero-argument factories such as
`Field(default_factory=list)` can appear in earlier snapshots.

Instructor also handles incomplete `Literal` and enum values.
`PartialLiteralMixin` is deprecated and can be removed from your models.

## Asynchronous streaming

`create_partial()` returns an async generator directly. Use
`contextlib.aclosing` if you might stop reading early.

```python
import asyncio
from contextlib import aclosing

import instructor
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int


async def main():
    client = instructor.from_provider("openai/gpt-6-luna", async_client=True)
    snapshots = client.create_partial(
        response_model=User,
        messages=[{"role": "user", "content": "John is 30 years old."}],
        snapshot_interval=8,
    )
    async with aclosing(snapshots):
        async for user in snapshots:
            print(user.name, user.age)


asyncio.run(main())
```

## Concurrent requests and direct handlers

The client passes the streaming flag per request. If you call a
registry handler's `parse_response` directly, pass `stream=True` or
`stream=False` explicitly. Legacy inference from `prepare_request`
can associate the wrong request with a reused model class.

Adapters that collect snapshots before returning can raise during setup.
Async request preparation can also make synchronous cache or media
calls. For an application deadline, include stream consumption and
cleanup. See [timeouts and cancellation](retrying.md#timeouts-and-whole-operation-deadlines)
and [streaming basics](../learning/streaming/basics.md).
