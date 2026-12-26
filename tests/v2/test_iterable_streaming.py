from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Union, cast

import pytest
from pydantic import BaseModel, RootModel

from instructor.v2.core.response_model import prepare_response_model
from instructor.v2.dsl.iterable import IterableBase, IterableModel


class User(BaseModel):
    name: str
    bio: str


class Weather(BaseModel):
    location: str


class GoogleSearch(BaseModel):
    query: str


def test_iterable_get_object_ignores_braces_inside_strings() -> None:
    obj, rest = IterableBase.get_object('{"bio": "a } b"},{"bio": "next"}', 0)

    assert obj == '{"bio": "a } b"}'
    assert rest == '{"bio": "next"}'


def test_iterable_get_object_handles_escaped_quotes_before_brace() -> None:
    obj, rest = IterableBase.get_object(
        '{"bio": "quote \\" } still string"},{"bio": "next"}',
        0,
    )

    assert obj == '{"bio": "quote \\" } still string"}'
    assert rest == '{"bio": "next"}'


def test_iterable_get_object_handles_even_backslashes_before_quote() -> None:
    obj, rest = IterableBase.get_object(
        r'{"bio": "ends \\"},{"bio": "next"}',
        0,
    )

    assert obj == r'{"bio": "ends \\"}'
    assert rest == '{"bio": "next"}'


def test_iterable_scan_object_resumes_like_a_full_rescan() -> None:
    payload = (
        '{"bio": "quote \\" } {"}, {"bio": "ends \\\\"}, '
        '{"x": {"y": "}"}, "z": [1, {"w": 2}]}, {"tail": "cut'
    )
    from instructor.v2.dsl.iterable import _TaskObjects

    scanner = _TaskObjects(unwrap_tasks=False)
    buffer = ""
    objects = []
    for char in payload:
        buffer += char
        expected, buffer = IterableBase.get_object(buffer, 0)
        actual = [obj for obj, _ in scanner.feed(char)]
        assert actual == ([expected] if expected is not None else [])
        objects.extend(actual)

    assert objects == [
        '{"bio": "quote \\" } {"}',
        '{"bio": "ends \\\\"}',
        '{"x": {"y": "}"}, "z": [1, {"w": 2}]}',
    ]
    assert "".join(scanner.buffer) == buffer[buffer.index("{") :]


def test_iterable_pending_escape_survives_empty_chunk() -> None:
    from instructor.v2.dsl.iterable import _TaskObjects

    scanner = _TaskObjects()
    prefix = '{"text":"\\'
    suffix = '"雪}[]"}'
    assert list(scanner.feed(prefix)) == []
    assert list(scanner.feed("")) == []
    assert list(scanner.feed(suffix + "{}")) == [
        (prefix + suffix, len(suffix)),
        ("{}", len(suffix) + 2),
    ]
    scanner.finish()


def test_iterable_tasks_from_chunks_handles_braces_inside_strings() -> None:
    chunks = [
        '{"tasks": [',
        '{"name": "Alice", "bio": "happy :}"}',
        ', {"name": "Bob", "bio": "plain"}',
        "]}",
    ]

    iterable_model = cast(Any, IterableModel(User))
    users = list(iterable_model.tasks_from_chunks(chunks))

    assert users == [
        User(name="Alice", bio="happy :}"),
        User(name="Bob", bio="plain"),
    ]


UNION_CHUNKS = [
    '{"tasks": [',
    '{"location": "Toronto"}',
    ', {"query": "super bowl winner"}',
    "]}",
]

EXPECTED_UNION_TASKS = [
    Weather(location="Toronto"),
    GoogleSearch(query="super bowl winner"),
]

TASK_TYPE_CASES = [pytest.param(Union[Weather, GoogleSearch], id="typing-union")]
RESPONSE_MODEL_CASES = [
    pytest.param(Iterable[Union[Weather, GoogleSearch]], id="typing-union")
]
TASK_TYPE_CASES.append(pytest.param(Weather | GoogleSearch, id="pep604-union"))
RESPONSE_MODEL_CASES.append(
    pytest.param(Iterable[Weather | GoogleSearch], id="pep604-union")
)


@pytest.mark.parametrize(
    "task_type",
    TASK_TYPE_CASES,
)
def test_iterable_streaming_parses_both_union_spellings(task_type: Any) -> None:
    """`A | B` must stream like `Union[A, B]`."""
    iterable_model = cast(Any, IterableModel(cast(type[BaseModel], task_type)))

    assert list(iterable_model.tasks_from_chunks(UNION_CHUNKS)) == EXPECTED_UNION_TASKS


@pytest.mark.parametrize(
    "response_model",
    RESPONSE_MODEL_CASES,
)
def test_create_iterable_response_model_streams_union_members(
    response_model: Any,
) -> None:
    prepared = cast(Any, prepare_response_model(response_model))

    assert prepared.__name__ == "IterableWeatherOrGoogleSearch"
    assert list(prepared.tasks_from_chunks(UNION_CHUNKS)) == EXPECTED_UNION_TASKS


def test_iterable_pep604_union_reports_unmatched_payload_as_value_error() -> None:
    iterable_model = cast(
        Any, IterableModel(cast(type[BaseModel], Weather | GoogleSearch))
    )

    with pytest.raises(ValueError, match="Failed to extract task type"):
        iterable_model.extract_cls_task_type('{"unrelated": true}')


@pytest.mark.asyncio
async def test_streaming_is_independent_of_chunk_boundaries() -> None:
    """Exercise every split, including escapes, strings and object delimiters."""
    import json

    expected = [
        User(name="Alice", bio='braces } {, brackets ][, quote " and slash \\'),
        User(name="Bob", bio="雪"),
    ]
    payload = json.dumps({"tasks": [user.model_dump() for user in expected]})
    model = cast(Any, IterableModel(User))
    partitions = [[payload[:i], payload[i:]] for i in range(len(payload) + 1)]
    partitions.append(list(payload))
    for chunks in partitions:
        assert list(model.tasks_from_chunks(chunks)) == expected, chunks

        async def source(parts=chunks):
            for chunk in parts:
                yield chunk

        actual = [item async for item in model.tasks_from_chunks_async(source())]
        assert actual == expected, chunks


# A stream cut off by the provider (e.g. at max_tokens) ends inside an item. The
# non-streaming path raises IncompleteOutputException for this; streaming must too,
# and must still yield every item that did arrive complete.
TRUNCATED_CHUNKS = [
    '{"tasks": [',
    '{"name": "Alice", "bio": "first"}',
    ', {"name": "Bob", "bio": "quote \\" and } inside, then cut',
]


def test_tasks_from_chunks_raises_when_stream_ends_inside_an_item() -> None:
    from instructor.v2.core.errors import IncompleteOutputException

    model = cast(Any, IterableModel(User))
    received = []
    with pytest.raises(IncompleteOutputException):
        for user in model.tasks_from_chunks(TRUNCATED_CHUNKS):
            received.append(user)

    assert received == [User(name="Alice", bio="first")]


@pytest.mark.asyncio
async def test_tasks_from_chunks_async_raises_when_stream_ends_inside_an_item() -> None:
    from instructor.v2.core.errors import IncompleteOutputException

    async def source():
        for chunk in TRUNCATED_CHUNKS:
            yield chunk

    model = cast(Any, IterableModel(User))
    received = []
    with pytest.raises(IncompleteOutputException):
        async for user in model.tasks_from_chunks_async(source()):
            received.append(user)

    assert received == [User(name="Alice", bio="first")]


@pytest.mark.parametrize(
    ("chunks", "expected"),
    [
        (['{"tasks": []}'], []),
        (
            ['{"tasks": [{"name": "Alice", "bio": "a { b"}]}'],
            [User(name="Alice", bio="a { b")],
        ),
        (
            ['{"tasks": [{"name": "Alice", "bio": "x"}], "note": "has { inside"}'],
            [User(name="Alice", bio="x")],
        ),
    ],
)
def test_tasks_from_chunks_complete_stream_does_not_raise(
    chunks: list[str], expected: list[User]
) -> None:
    model = cast(Any, IterableModel(User))
    assert list(model.tasks_from_chunks(chunks)) == expected


# One task object; wrapper siblings must never add tasks.
A = '{"name":"a","bio":"x"}'


@pytest.mark.parametrize("split", [False, True], ids=["whole", "per-char"])
@pytest.mark.parametrize(
    ("payload", "names"),
    [
        (f'{{"tasks":[{A}],"meta":{{"name":"zz","bio":"y"}}}}', ["a"]),
        (f'{{"tasks":[{A}],"meta":[{{"name":"]}}","bio":"["}},{A}]}}', ["a"]),
        (
            f'{{"tasks":[{A}],"meta":{{"name":"zz"}}}}{{"name":"b","bio":"z"}}',
            ["a", "b"],
        ),
        (f"[{A},{A}]", ["a", "a"]),
    ],
    ids=["sibling-object", "brackets-in-strings", "object-after-wrapper", "bare"],
)
def test_tasks_wrapper_sibling_keys_are_ignored(
    payload: str, names: list[str], split: bool
) -> None:
    model = cast(Any, IterableModel(User))
    chunks = list(payload) if split else [payload]

    assert [user.name for user in model.tasks_from_chunks(chunks)] == names


class Score(RootModel[int]):
    pass


class Label(RootModel[str]):
    pass


class Vector(RootModel[list[int]]):
    pass


class Flag(RootModel[bool]):
    pass


class MaybeScore(RootModel[int | None]):
    pass


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_cls", "payload", "expected"),
    [
        (Score, '{"tasks":[1,2,-30]}', [Score(1), Score(2), Score(-30)]),
        (
            Label,
            r'{"tasks":["alpha","quote \" , ] } \\",""]}',
            [Label("alpha"), Label('quote " , ] } \\'), Label("")],
        ),
        (
            Vector,
            '{"tasks":[[1,2],[],[3,4]]}',
            [Vector([1, 2]), Vector([]), Vector([3, 4])],
        ),
        (Flag, '{"tasks":[true,false]}', [Flag(True), Flag(False)]),
        (
            MaybeScore,
            '{"tasks":[1,null,2]}',
            [MaybeScore(1), MaybeScore(None), MaybeScore(2)],
        ),
        (Score, "[10, 20]", [Score(10), Score(20)]),
        (Score, '{"tasks":[1,2],"meta":[3,4]}', [Score(1), Score(2)]),
    ],
    ids=[
        "int-root",
        "str-root-escapes",
        "array-root",
        "bool-root",
        "null-root",
        "bare-array",
        "wrapper-sibling-ignored",
    ],
)
async def test_iterable_streaming_supports_non_object_root_models(
    model_cls: type[BaseModel], payload: str, expected: list[BaseModel]
) -> None:
    model = cast(Any, IterableModel(model_cls))
    partitions = [[payload[:i], payload[i:]] for i in range(len(payload) + 1)]
    partitions.append(list(payload))

    for chunks in partitions:
        assert list(model.tasks_from_chunks(chunks)) == expected, chunks

        async def source(parts=chunks):
            for chunk in parts:
                yield chunk

        actual = [item async for item in model.tasks_from_chunks_async(source())]
        assert actual == expected, chunks


@pytest.mark.parametrize(
    ("model_cls", "chunks", "expected_prefix"),
    [
        (Score, ['{"tasks":[1, ', "2"], [Score(1)]),
        (Label, ['{"tasks":["ok", "cut'], [Label("ok")]),
        (Vector, ['{"tasks":[[1], [2, 3'], [Vector([1])]),
    ],
    ids=["truncated-primitive", "truncated-string", "truncated-array"],
)
def test_tasks_from_chunks_raises_on_truncated_non_object_item(
    model_cls: type[BaseModel], chunks: list[str], expected_prefix: list[BaseModel]
) -> None:
    from instructor.v2.core.errors import IncompleteOutputException

    model = cast(Any, IterableModel(model_cls))
    received: list[BaseModel] = []
    with pytest.raises(IncompleteOutputException):
        for item in model.tasks_from_chunks(chunks):
            received.append(item)

    assert received == expected_prefix


def test_create_iterable_streams_root_model_items_end_to_end() -> None:
    import json

    import httpx
    from openai import OpenAI

    import instructor

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        fn = body["tools"][0]["function"]
        common = {"id": "synthetic", "created": 1, "model": body["model"]}
        args = '{"tasks":[1,2]}'
        chunks = []
        for index, part in enumerate([args[:10], args[10:]]):
            call: dict[str, Any] = {"index": 0, "function": {"arguments": part}}
            if index == 0:
                call.update(id="call_1", type="function")
                call["function"]["name"] = fn["name"]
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
        sse = (
            "".join(
                "data: "
                + json.dumps(dict(common, object="chat.completion.chunk", **c))
                + "\n\n"
                for c in chunks
            )
            + "data: [DONE]\n\n"
        )
        return httpx.Response(
            200, headers={"Content-Type": "text/event-stream"}, content=sse
        )

    with OpenAI(
        api_key="synthetic-not-a-real-key",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    ) as sdk:
        client = instructor.from_openai(sdk, mode=instructor.Mode.TOOLS)
        items = list(
            client.create_iterable(
                response_model=Score,
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": "Synthetic scores"}],
                max_retries=0,
            )
        )

    assert items == [Score(1), Score(2)]
