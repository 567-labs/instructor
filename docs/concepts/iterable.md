---
title: Stream records
description: Use create_iterable to stream Pydantic models or unions from one response. Handle truncation and close sync or async streams.
---

# Stream records with create_iterable {#multi-task-and-streaming}

Pass the type of **one item** to `client.create_iterable`. Instructor
validates each complete record as it arrives. A single response can
contain many records.

Use [list extraction](lists.md) when you need the whole collection before
you act. Use [`create_partial`](partial.md) to watch fields appear on one
object.

## Synchronous usage

Install `instructor[openai]` and set `OPENAI_API_KEY` for this example.

```python
from contextlib import closing

import instructor
from pydantic import BaseModel


class User(BaseModel):
    name: str
    age: int


client = instructor.from_provider("openai/gpt-6-luna")
records = client.create_iterable(
    response_model=User,
    messages=[{"role": "user", "content": "John is 30. Mary is 27."}],
)
with closing(records):
    for user in records:
        print(user.name, user.age)
```

The equivalent lower-level call uses `client.create(..., stream=True,
response_model=Iterable[User])` with `Iterable` from `collections.abc`.

## Asynchronous usage

Use a union when the response can contain different kinds of records.
Check that the provider and mode support the generated `anyOf` schema.
The async `create_iterable` method returns an async generator directly.

```python
import asyncio
from contextlib import aclosing
from typing import Literal

import instructor
from pydantic import BaseModel


class Weather(BaseModel):
    city: str
    units: Literal["imperial", "metric"]


class Search(BaseModel):
    query: str


async def main():
    client = instructor.from_provider("openai/gpt-6-luna", async_client=True)
    records = client.create_iterable(
        response_model=Weather | Search,
        messages=[
            {
                "role": "user",
                "content": "Get the temperature in Toronto in Celsius and search for train times.",
            }
        ],
    )
    async with aclosing(records):
        async for record in records:
            print(record)


asyncio.run(main())
```

If you use `client.create(..., stream=True, response_model=Iterable[T])`
on an async client, **await** that call to get the async iterator.

## Stopping iteration early

The synchronous `create_iterable` can open a response before the first
`next()`. Close it even if you decide to read nothing. With the shared
parser, `close()` releases a closable provider stream without reading it.
The async `create_iterable` starts the request when iteration begins.

Use `closing` or `aclosing` as shown above to release a stream on
`break`, an exception or an early return. A `break` alone does not close
a Python generator.

Catch `IncompleteOutputException` around iteration. A token limit or an
unfinished record can raise after earlier validated records have been
yielded. Those records remain usable, but the collection may be incomplete.
Restarting the extraction can repeat them.

### Markdown output and multiple tool calls

The shared parser treats fields beside a top-level `tasks` array as
metadata. A nested `tasks` field inside an item belongs to that item.
Interleaved OpenAI tool calls are assembled by call index.

In Markdown mode, a fenced JSON block takes precedence over JSON in
surrounding prose. A fenced value becomes available when its outer object
or array closes. With no fence, bare candidates are emitted in order at
the end of the stream.

### Parsing chunks directly

When reading saved JSON chunks with `tasks_from_chunks` or
`tasks_from_chunks_async`, set `require_closed_list=True` to reject a
stream that ends after a complete item but before its array or enclosing
object closes. By default, the parser accepts a stop between complete
items. It always rejects an unfinished item.

When calling `extract_json_from_stream` or its async counterpart on
known bare JSON, set `prefer_fenced=False` to consume each completed
value immediately.

See [streaming basics](../learning/streaming/basics.md) and
[list extraction](../learning/patterns/list_extraction.md) for tutorials.
