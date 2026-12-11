---
authors:
- jxnl
categories:
- LLM Techniques
comments: true
date: 2023-11-13
description: "Master Python asyncio.gather and asyncio.as_completed for efficient concurrent LLM processing with Instructor. Learn async programming patterns, rate limiting, and performance optimization for AI applications."
draft: false
slug: learn-async
tags:
- asyncio
- asyncio.gather
- asyncio.as_completed
- OpenAI
- Python
- data processing
- async programming
- concurrent processing
- LLM optimization
---

# Mastering Python asyncio.gather and asyncio.as_completed for LLM Processing

When a program needs several independent extractions, it can reuse an
async client and overlap network requests. How you collect the results
depends on whether the order matters.

<!-- more -->

*Revised for [Instructor 2.0](../../concepts/migration.md) in December 2026.*

## Understanding asyncio.gather vs asyncio.as_completed

| Function | When results are available | Order |
| --- | --- | --- |
| `asyncio.gather` | Once all tasks succeed | Input order |
| `asyncio.as_completed` | As each task finishes | Completion order |

The second option is useful for showing progress. Both operate on
whole requests. To preview fields within a single response, see
[streaming partial objects](../../concepts/partial.md).

## Complete setup

Install `instructor[openai]` and set `OPENAI_API_KEY`. The following
[runnable script](https://github.com/567-labs/instructor/blob/main/examples/learn-async/run.py)
limits concurrent requests to two and returns results in input order.

```python
--8<-- "examples/learn-async/run.py"
```

The `finally` block cancels unfinished work and waits for it before
the SDK client closes. Cancelling a local task cannot recall a request
the server already received.

## Process results in completion order

Use this function in place of `asyncio.gather` inside the `try` block
above. Keep the existing `finally` block for cleanup.

```python
async def collect(tasks: list[asyncio.Task[Person]]) -> list[Person]:
    people = []
    for pending in asyncio.as_completed(tasks):
        person = await pending
        people.append(person)
        print(person.name)
    return people
```

Call `return await collect(tasks)`. If two inputs can produce the
same name, return the original input index with each result so you
can match answers to their sources.

## Concurrency and rate limits

A semaphore limits requests in flight. A fast server can still exhaust
a per-minute request or token budget. Check provider limits and SDK
retry settings. For a large input, submit bounded groups or use a
[batch job](../../concepts/batch.md) to avoid allocating one task per item.
