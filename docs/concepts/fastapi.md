---
title: Use Instructor in FastAPI
description: Share a client across requests, return validated records and stream complete records as server-sent events.
---

# Integrating Pydantic Models with FastAPI

FastAPI can use the same return type that Instructor validates. A shared
async SDK client lets concurrent requests reuse its connections.

## Create the Application

Install `instructor[openai]`, `fastapi` and `uvicorn`, then set
`OPENAI_API_KEY`. Save this example as `main.py`. FastAPI's lifespan
opens the SDK client on startup and closes it on shutdown.

```python
from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager

import instructor
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from openai import AsyncOpenAI
from pydantic import BaseModel, Field


class UserData(BaseModel):
    query: str = Field(min_length=1, max_length=4000)


class UserDetail(BaseModel):
    name: str
    age: int


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with AsyncOpenAI(max_retries=0) as sdk:
        app.state.client = instructor.from_openai(sdk, model="gpt-6-luna")
        yield


app = FastAPI(lifespan=lifespan)


@app.post("/endpoint", response_model=UserDetail)
async def extract_one(data: UserData, request: Request) -> UserDetail:
    client: instructor.AsyncInstructor = request.app.state.client
    return await client.create(
        response_model=UserDetail,
        messages=[{"role": "user", "content": data.query}],
        max_retries=1,
    )


@app.post("/extract")
async def extract_many(data: UserData, request: Request) -> StreamingResponse:
    client: instructor.AsyncInstructor = request.app.state.client

    async def events() -> AsyncIterator[str]:
        records = client.create_iterable(
            response_model=UserDetail,
            messages=[{"role": "user", "content": data.query}],
            max_retries=0,
        )
        async with aclosing(records):
            async for user in records:
                yield f"data: {user.model_dump_json()}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")
```

This application [wraps an existing SDK client](patching.md) so its
lifetime is explicit. To let Instructor create the SDK client, see
[async client setup](from_provider.md#async-clients).

## Streaming Responses with FastAPI

`/endpoint` accepts a JSON request such as
`{"query": "John is 30 years old."}` and returns one record.
`/extract` accepts the same shape and streams each validated record
as an event. The blank line terminates each event. This example emits
`[DONE]` only when iteration finishes normally.

Handle an interrupted connection or a missing final event as an
incomplete response. Review [stream cleanup](iterable.md#stopping-iteration-early)
and [request budgets](retrying.md) before serving real traffic.

## Automatic Documentation with FastAPI

Run `uvicorn main:app` locally and open `http://127.0.0.1:8000/docs` to
inspect the input and output schemas. Calling either endpoint sends data
to the provider. Add authentication, rate limits and error handling
before exposing the application to other users.
