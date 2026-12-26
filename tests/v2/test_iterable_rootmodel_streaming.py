from __future__ import annotations

from collections.abc import Iterable
import json
from typing import Any, cast

import instructor
import pytest
from openai import AsyncOpenAI, OpenAI
from pydantic import BaseModel, RootModel

from instructor.v2.dsl.iterable import IterableModel
from tests import openai_http


class Score(RootModel[int]):
    pass


class Label(RootModel[str]):
    pass


class Row(RootModel[list[int]]):
    pass


class Point(BaseModel):
    x: int
    y: int


ROOT_TASK_CASES = [
    pytest.param(Score, [1, 2], [Score(root=1), Score(root=2)], id="int-root"),
    pytest.param(
        Label,
        ["a", 'quote " slash \\ } ['],
        [Label(root="a"), Label(root='quote " slash \\ } [')],
        id="str-root",
    ),
    pytest.param(
        Row,
        [[1, 2], [3]],
        [Row(root=[1, 2]), Row(root=[3])],
        id="array-root",
    ),
    pytest.param(
        Point,
        [{"x": 1, "y": 2}, {"x": 3, "y": 4}],
        [Point(x=1, y=2), Point(x=3, y=4)],
        id="object-items",
    ),
]


@pytest.mark.parametrize(("root_model", "values", "expected"), ROOT_TASK_CASES)
@pytest.mark.asyncio
async def test_iterable_streams_root_model_non_object_items(
    root_model: type[BaseModel], values: list[Any], expected: list[Any]
) -> None:
    model = cast(Any, IterableModel(root_model))
    payload = json.dumps({"tasks": values})

    assert list(model.tasks_from_chunks([payload])) == expected
    assert list(model.tasks_from_chunks(list(payload))) == expected
    for index in range(len(payload) + 1):
        assert (
            list(model.tasks_from_chunks([payload[:index], payload[index:]]))
            == expected
        )

    async def source(parts: list[str]):
        for part in parts:
            yield part

    assert [
        item async for item in model.tasks_from_chunks_async(source([payload]))
    ] == expected
    assert [
        item async for item in model.tasks_from_chunks_async(source(list(payload)))
    ] == expected


def _sse_stream(args: str, tool_name: str, model: str) -> bytes:
    chunks = []
    for index, start in enumerate(range(0, len(args), 7)):
        call: dict[str, Any] = {
            "index": 0,
            "function": {"arguments": args[start : start + 7]},
        }
        if index == 0:
            call.update(id="call_1", type="function")
            call["function"]["name"] = tool_name
        chunks.append(
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"tool_calls": [call]},
                        "finish_reason": None,
                    }
                ]
            }
        )
    chunks.append(
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]}
    )
    common = {"id": "synthetic", "created": 1, "model": model}
    body = "".join(
        "data: "
        + json.dumps(dict(common, object="chat.completion.chunk", **chunk))
        + "\n\n"
        for chunk in chunks
    )
    return (body + "data: [DONE]\n\n").encode()


def _mock_openai_transport(args: str):
    def respond(request: Any) -> Any:
        body = json.loads(request.content)
        tool = body["tools"][0]["function"]
        if body.get("stream"):
            return openai_http.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=_sse_stream(args, tool["name"], body["model"]),
            )
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": tool["name"], "arguments": args},
                }
            ],
        }
        return openai_http.Response(
            200,
            json={
                "id": "synthetic",
                "object": "chat.completion",
                "created": 1,
                "model": body["model"],
                "choices": [
                    {"index": 0, "message": message, "finish_reason": "tool_calls"}
                ],
            },
        )

    return respond


@pytest.mark.parametrize(("root_model", "values", "expected"), ROOT_TASK_CASES)
def test_create_iterable_yields_root_model_items_sync(
    root_model: type[BaseModel], values: list[Any], expected: list[Any]
) -> None:
    respond = _mock_openai_transport(json.dumps({"tasks": values}))
    with OpenAI(
        api_key="synthetic-not-a-real-key",
        max_retries=0,
        http_client=openai_http.Client(transport=openai_http.MockTransport(respond)),
    ) as sdk:
        client: Any = instructor.from_openai(sdk, mode=instructor.Mode.TOOLS)
        kwargs = {
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "extract"}],
            "max_retries": 0,
        }
        response_model = cast(Any, Iterable)[root_model]
        assert client.create(response_model=response_model, **kwargs) == expected
        assert (
            list(client.create_iterable(response_model=root_model, **kwargs))
            == expected
        )


@pytest.mark.parametrize(("root_model", "values", "expected"), ROOT_TASK_CASES)
@pytest.mark.asyncio
async def test_create_iterable_yields_root_model_items_async(
    root_model: type[BaseModel], values: list[Any], expected: list[Any]
) -> None:
    respond = _mock_openai_transport(json.dumps({"tasks": values}))
    async with AsyncOpenAI(
        api_key="synthetic-not-a-real-key",
        max_retries=0,
        http_client=openai_http.AsyncClient(
            transport=openai_http.MockTransport(respond)
        ),
    ) as sdk:
        client: Any = instructor.from_openai(sdk, mode=instructor.Mode.TOOLS)
        items = [
            item
            async for item in client.create_iterable(
                response_model=root_model,
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": "extract"}],
                max_retries=0,
            )
        ]
        assert items == expected


@pytest.mark.parametrize(
    ("task_model", "chunks"),
    [
        (Score, ['{"tasks":[1, "unterminated']),
        (Row, ['{"tasks":[[1, 2']),
        (Score, ['{"tasks":[12']),
    ],
)
def test_tasks_from_chunks_raises_on_unfinished_non_object_item(
    task_model: type[BaseModel], chunks: list[str]
) -> None:
    from instructor.v2.core.errors import IncompleteOutputException

    model = cast(Any, IterableModel(task_model))
    with pytest.raises(IncompleteOutputException):
        list(model.tasks_from_chunks(chunks))
