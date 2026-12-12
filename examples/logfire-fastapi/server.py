"""Trace requests locally and share one async SDK client for the app's lifetime."""

import asyncio
from contextlib import aclosing, asynccontextmanager

import logfire
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from openai import AsyncOpenAI
from pydantic import BaseModel

import instructor


class UserData(BaseModel):
    query: str


class MultipleUserData(BaseModel):
    queries: list[str]


class UserDetail(BaseModel):
    name: str
    age: int


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with AsyncOpenAI() as sdk:
        with logfire.instrument_openai(sdk, suppress_other_instrumentation=False):
            app.state.client = instructor.from_openai(sdk, model="gpt-6-luna")
            app.state.limit = asyncio.Semaphore(4)
            yield


app = FastAPI(lifespan=lifespan)
logfire.configure(send_to_logfire=False)
logfire.instrument_fastapi(app)


async def extract_user(query: str) -> UserDetail:
    client: instructor.AsyncInstructor = app.state.client
    async with app.state.limit:
        return await client.create(
            response_model=UserDetail, messages=[{"role": "user", "content": query}]
        )


@app.post("/user")
async def user(data: UserData) -> UserDetail:
    return await extract_user(data.query)


@app.post("/many-users")
async def extract_many_users(data: MultipleUserData) -> list[UserDetail]:
    return await asyncio.gather(*(extract_user(query) for query in data.queries))


@app.post("/extract", response_class=StreamingResponse)
async def extract(data: UserData):
    client: instructor.AsyncInstructor = app.state.client

    async def generate():
        stream = client.create_iterable(
            response_model=UserDetail,
            messages=[{"role": "user", "content": data.query}],
        )
        async with app.state.limit, aclosing(stream) as users:
            async for user in users:
                yield f"data: {user.model_dump_json()}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")
