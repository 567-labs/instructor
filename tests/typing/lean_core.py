"""Typed local extractors, without a provider SDK."""

from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator, Generator, Iterable
from dataclasses import dataclass
from io import BytesIO
from typing import Annotated, Any, Literal

from pydantic import BaseModel
from typing_extensions import assert_type

import instructor
from instructor import AsyncInstructor, Instructor, patch


class Item(BaseModel):
    key: int


@dataclass(frozen=True, slots=True)
class Hit:
    label: Literal["yes", "no"]


def create(**kwargs: Any) -> object:
    return kwargs


def check_core(client: Instructor) -> None:
    from instructor.v2.core.response_model import prepare_response_model
    from instructor.v2.dsl.parallel import ParallelBase, ParallelModel

    assert_type(instructor.ResponseSchema.openai_schema, dict[str, Any])
    assert_type(instructor.ResponseSchema.anthropic_schema, dict[str, Any])
    assert_type(ParallelModel(Iterable[Item]), ParallelBase[Item])
    ParallelModel(Item)  # ty: ignore[invalid-argument-type]
    assert_type(prepare_response_model(None), None)
    assert_type(prepare_response_model(Item), type[Item])
    assert_type(prepare_response_model(Literal["yes"]), type[BaseModel])

    turns: list[instructor.Message] = [{"role": "tool", "tool_call_id": "a", "content": "hit"}]
    assert_type(client.create(Item, turns), Item)
    client.create(Item, [{"role": "assistant", "tool_calls": []}])
    client.create_with_completion([{"role": "systme"}], Item)  # ty: ignore[invalid-argument-type]
    instructor.Message(role="user", content=3)  # ty: ignore[invalid-argument-type]

    image = instructor.ImageWithCacheControl.from_image_params({"type": "image", "source": b"GIF89a"})
    assert_type(image.to_openai(mode=instructor.Mode.TOOLS), dict[str, Any])
    assert_type(instructor.PDF.from_path("file.pdf"), instructor.PDF)
    wrapped = patch(create=create)
    assert_type(wrapped(response_model=Item), Item)
    assert_type(client.create(Item, [], validation_feedback="compact"), Item)

    assert_type(wrapped(response_model=Literal["yes", "no"]), Literal["yes", "no"])
    assert_type(client.responses.create("tag", response_model=Annotated[int, "count"]), int)
    assert_type(client.create(int | str, []), int | str)
    assert_type(client.create(Item | None, [], token_budget=5), Item | None)
    assert_type(client.responses.create(input="person", response_model=Item | None, token_budget=5), Item | None)
    assert_type(client.responses.create("unstructured"), Any)
    history = [{"type": "function_call_output", "call_id": "fn", "output": "42"}, Item(key=1)]
    assert_type(client.responses.create(input=iter(history), response_model=Item), Item)
    client.responses.create(input=5, response_model=Item)  # ty: ignore[invalid-argument-type]
    client.responses.create("q", Hit, validation_feedback="bad")  # ty: ignore[invalid-argument-type]
    assert_type(client.create(Hit, []), Hit)
    assert_type(client.create_iterable([], int | str), Generator[int | str, None, None])
    assert_type(client.create_with_completion([], Literal[True]), tuple[Literal[True], Any])
    assert_type(client.create(None, []), Any)

    # ty reports an unused suppression if any of these become accepted.
    client.create(Item, [], validation_feedback="compcat")  # ty: ignore[invalid-argument-type]
    client.create(Item | None, [], token_budget="five")  # ty: ignore[invalid-argument-type]
    client.create_with_completion([], Item, token_budget="five")  # ty: ignore[invalid-argument-type]
    client.create_partial(str, [])  # ty: ignore[invalid-argument-type]
    client.responses.create_partial("q", Item, context="bad")  # ty: ignore[invalid-argument-type]
    wrapped(response_model=Item, cache_ttl="two")  # ty: ignore[invalid-argument-type]


async def check_async(client: AsyncInstructor) -> None:
    assert_type(await client.create(Item, [], token_budget=4), Item)
    assert_type(await client.create(None, []), Any)
    assert_type(await client.create(Hit | None, [], token_budget=4), Hit | None)
    assert_type(await client.create(AsyncIterator[Item], []), AsyncIterator[Item])
    async for item in await client.responses.create("items", response_model=AsyncIterable[Item]):
        assert_type(item, Item)
    assert_type(client.create_iterable([], Literal["ok"]), AsyncGenerator[Literal["ok"], None])
    assert_type(await client.create(Literal["yes", "no"], []), Literal["yes", "no"])
    assert_type(await client.responses.create("extract", response_model=int | str, token_budget=4), int | str)
    assert_type(await client.responses.create(input="unstructured", response_model=None), Any)
    await client.create(Hit | None, [], token_budget="four")  # ty: ignore[invalid-argument-type]
    await client.create(Item, [], validation_feedback="tiny")  # ty: ignore[invalid-argument-type]


def check_factory(dynamic: bool) -> None:
    from instructor import AsyncDecisionsClient, DecisionsClient, Mode, from_provider

    assert_type(from_provider("openai/m", async_client=dynamic), Instructor | AsyncInstructor)
    options = instructor.RequestOptions(context={"account": 42}, strict=True)
    assert_type(from_provider("anthropic/m", mode=Mode.TOOLS, **options), Instructor)
    assert_type(from_provider("openai/m", True, mode=Mode.JSON), AsyncInstructor)
    decisions = from_provider("openai/m", False, None, Mode.DECISIONS)
    assert_type(decisions, DecisionsClient)
    assert_type(from_provider("openrouter/m", True, None, Mode.DECISIONS), AsyncDecisionsClient)
    assert_type(from_provider("typesafe/m", dynamic, mode=Mode.DECISIONS), DecisionsClient | AsyncDecisionsClient)
    from_provider("typesafe/m", mode=Mode.DECISIONS, cache_ttl=30)  # ty: ignore[invalid-argument-type]
    from_provider("typesafe/m", mode=Mode.DECISIONS, http_client=object())  # ty: ignore[no-matching-overload]
    assert_type(decisions.create(response_model=Item, input="q"), Item)
    decisions.create(response_model=Item, promt_cache_key="q")  # ty: ignore[unknown-argument]
    instructor.from_provder("openai/m")  # ty: ignore[unresolved-attribute]
    from_provider("openai/m", mode="bad")  # ty: ignore[no-matching-overload]
    from_provider("openai/m", validation_feedback="bad")  # ty: ignore[invalid-argument-type]
    from_provider("openai/m", context=42)  # ty: ignore[invalid-argument-type]


def check_dynamic_mode(mode: instructor.Mode | None) -> None:
    assert_type(instructor.from_provider("openai/m", mode=mode), Instructor | instructor.DecisionsClient)
    assert_type(
        instructor.from_provider("openai/m", True, mode=mode), AsyncInstructor | instructor.AsyncDecisionsClient
    )


def check_results() -> None:
    from instructor.v2 import dsl, validation
    from instructor.v2.dsl import ListResponse
    from instructor.v2.dsl.maybe import MaybeBase

    assert_type(dsl.Maybe(Item), type[MaybeBase[Item]])
    _ = dsl.Partail  # ty: ignore[unresolved-attribute]
    _ = validation.llm_validtor  # ty: ignore[unresolved-attribute]

    rows = ListResponse([Item(key=1)])
    assert_type(rows[0], Item)
    assert_type(rows[:1], ListResponse[Item])


async def check_explicit_validation() -> None:
    from instructor.v2.validation import run_async_validators

    assert_type(await run_async_validators(Item(key=1), context=None), Item)
    assert_type(await run_async_validators([Item(key=1)], context=None), list[Item])


def check_decisions(levels: list[str]) -> None:
    from instructor.decisions import Choice, Choices, Level, Question, Score

    class Category(Choices):
        NEWS = Choice(description="Current events", value="news")

    assert_type(Category.NEWS.value, str)
    assert_type(Category.NEWS.choice, Choice)
    assert_type(Score("Quality?", levels), Score)
    assert_type(Question({"rule": ["relevance"]}), Question)
    Level(None)  # ty: ignore[invalid-argument-type]
    Choice(description=23)  # ty: ignore[invalid-argument-type]


def check_retry_details() -> None:
    from instructor.v2.core.errors import TokenBudgetExceeded

    exc = TokenBudgetExceeded("limit", budget=20, n_attempts=1, total_usage=None)
    assert_type(exc.n_attempts, int)
    assert_type(exc.budget, int)
    assert_type(exc.messages, list[Any] | None)
    TokenBudgetExceeded(budget=20, total_usage=None)  # ty: ignore[missing-argument]
    TokenBudgetExceeded(
        budget=20,
        n_attempts=1,
        total_usage=None,
        messages="oops",  # ty: ignore[invalid-argument-type]
    )


def check_v2_namespace() -> None:
    from instructor import v2
    from instructor.v2 import core

    assert_type(v2.mode_registry, core.ModeRegistry)
    assert_type(core.analyze_schema(Item), v2.SchemaAnalysis)
    assert_type(v2.select_mode(Item, v2.Provider.OPENAI), instructor.Mode)
    assert_type(v2.mode_registry.get_handlers(v2.Provider.OPENAI, v2.Mode.TOOLS), core.ModeHandlers)
    v2.from_openaai()  # ty: ignore[unresolved-attribute]
    core.analize_schema(Item)  # ty: ignore[unresolved-attribute]


def check_batch(path: str | None, rows: list[list[dict[str, Any]]]) -> None:
    batch = instructor.BatchProcessor("openai/local", Item)
    assert_type(batch.create_batch_from_messages(rows), BytesIO)
    assert_type(batch.create_batch_from_messages(rows, "out.jsonl"), str)
    assert_type(batch.create_batch_from_messages(iter(rows), path), str | BytesIO)
    for result in batch.parse_results(""):
        if result.success:
            assert_type(result.result, Item)
        else:
            assert_type(result.error_type, str)
