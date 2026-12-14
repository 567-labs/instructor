from __future__ import annotations

from typing import Any

import openai
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel
from typing_extensions import assert_type

from instructor import (
    AsyncInstructor,
    Instructor,
    IterableModel,
    Maybe,
    Mode,
    Partial,
    from_anyscale,
    from_databricks,
    from_deepseek,
    from_openai,
    from_openrouter,
    from_provider,
    from_together,
    response_schema,
)
from instructor.decisions.client import AsyncDecisionsClient, DecisionsClient
from instructor.v2.dsl.maybe import MaybeBase


class User(BaseModel):
    name: str


def check_public_factories(sync_client: openai.OpenAI, async_client: openai.AsyncOpenAI, mode: Mode) -> None:
    from instructor import v2
    from instructor.v2.providers import openai as provider

    assert_type(v2.from_openai(async_client), AsyncInstructor)
    assert_type(provider.from_openai(sync_client), Instructor)
    assert_type(from_openai(sync_client), Instructor)
    assert_type(from_openai(async_client), AsyncInstructor)
    assert_type(from_openai(sync_client, mode=Mode.DECISIONS), DecisionsClient)
    assert_type(from_openai(async_client, mode=Mode.DECISIONS), AsyncDecisionsClient)
    assert_type(from_openai(sync_client, mode), Instructor | DecisionsClient)
    assert_type(from_openai(async_client, mode), AsyncInstructor | AsyncDecisionsClient)
    assert_type(from_openrouter(sync_client), Instructor)
    assert_type(from_openrouter(async_client), AsyncInstructor)
    from_openai(sync_client, validation_feedback="compactt")  # ty: ignore[no-matching-overload]
    from_openai(sync_client, Mode.DECISIONS, timeout="slow")  # ty: ignore[no-matching-overload]
    from_openrouter(async_client, validation_feedback="compactt")  # ty: ignore[no-matching-overload]
    for gateway in (from_anyscale, from_together, from_databricks, from_deepseek):
        assert_type(gateway("model"), Instructor)
        assert_type(gateway("model", async_client=True), AsyncInstructor)
        assert_type(gateway(sync_client), Instructor)
        assert_type(gateway(async_client), AsyncInstructor)
    assert_type(from_provider("openai/gpt-4o-mini"), Instructor)
    assert_type(from_provider("openai/gpt-4o-mini", async_client=True), AsyncInstructor)


def check_public_model_helpers() -> None:
    assert_type(response_schema(User), type[User])
    assert_type(Maybe(User), type[MaybeBase[User]])
    assert_type(Partial[User], type[User])
    tasks = IterableModel(User)
    assert_type(tasks.model_validate({"tasks": []}).tasks, list[User])
    assert_type(next(tasks.tasks_from_chunks([])), User)


async def check_responses_on_installed_clients(sync_client: Instructor, async_client: AsyncInstructor) -> None:
    assert_type(sync_client.responses.create(input="one", response_model=User), User)
    item, _ = await async_client.responses.create_with_completion(input="one", response_model=User)
    assert_type(item, User)


async def check_provider_kwargs(sync: Instructor, remote: AsyncInstructor) -> None:
    turns: list[ChatCompletionMessageParam] = [{"role": "user", "content": "lookup"}]
    assert_type(sync.create(User, turns, validation_feedback="compact", seed=42), User)
    assert_type(await remote.create(User, [], validation_feedback="compact", seed=42), User)
    assert_type(await remote.create(None, []), Any)
    assert_type(sync.create_with_completion([], int), tuple[int, Any])


def check_typed_dict(client: Instructor) -> None:
    from typing_extensions import NotRequired, ReadOnly, TypedDict

    class Record(TypedDict):
        schema: str
        count: NotRequired[ReadOnly[int]]

    result = client.create(Record, [])
    assert_type(result["schema"], str)
    assert_type(result.get("count"), int | None)
    assert_type(result.get("count", 0), int)
    if "count" in result:
        assert_type(result["count"], int)
