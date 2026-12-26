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


# Streaming `create_iterable` dropped non-object RootModel items because the
# scanner only yielded brace-delimited objects (#3288).


class Score(RootModel[int]):
    pass


class Label(RootModel[str]):
    pass


class Pair(RootModel[list[Any]]):
    pass


class Ratio(RootModel[float]):
    pass


class Flag(RootModel[bool]):
    pass


class MaybeScore(RootModel[int | None]):
    pass


ROOT_MODEL_CASES = [
    pytest.param(Score, {"tasks": [1, -2, 30]}, id="int"),
    pytest.param(Ratio, {"tasks": [1.5, -2.25e3]}, id="float"),
    pytest.param(
        Label,
        {
            "tasks": [
                "a",
                'b "] c',
                "",
                'quote " and slash \\',
                "tab\tend",
                "comma, brace { ]",
                "\u005d",
            ]
        },
        id="str",
    ),
    pytest.param(
        Pair,
        {"tasks": [[1, 2], [3], [], [[4], [5]], [{"a": "}"}], ["x, y"]]},
        id="array",
    ),
    pytest.param(Flag, {"tasks": [True, False]}, id="bool"),
    pytest.param(MaybeScore, {"tasks": [1, None, 3]}, id="null"),
    pytest.param(User, {"tasks": [{"name": "a", "bio": "b"}]}, id="object"),
]


def _chunkings(payload: str) -> list[list[str]]:
    chunkings = [[payload], list(payload)]
    chunkings.extend([payload[:i], payload[i:]] for i in range(len(payload) + 1))
    return chunkings


@pytest.mark.parametrize(("task_type", "payload"), ROOT_MODEL_CASES)
def test_tasks_from_chunks_yields_non_object_root_model_items(
    task_type: Any, payload: dict[str, Any]
) -> None:
    import json

    model = cast(Any, IterableModel(task_type))
    expected = [task_type.model_validate(item) for item in payload["tasks"]]
    text = json.dumps(payload)

    for chunks in _chunkings(text):
        assert list(model.tasks_from_chunks(chunks)) == expected, chunks


@pytest.mark.asyncio
@pytest.mark.parametrize(("task_type", "payload"), ROOT_MODEL_CASES)
async def test_tasks_from_chunks_async_yields_non_object_root_model_items(
    task_type: Any, payload: dict[str, Any]
) -> None:
    import json

    model = cast(Any, IterableModel(task_type))
    expected = [task_type.model_validate(item) for item in payload["tasks"]]

    async def source(parts: list[str]):
        for chunk in parts:
            yield chunk

    for chunks in _chunkings(json.dumps(payload)):
        actual = [item async for item in model.tasks_from_chunks_async(source(chunks))]
        assert actual == expected, chunks


def test_tasks_from_chunks_ignores_wrapper_siblings_after_scalar_items() -> None:
    model = cast(Any, IterableModel(Score))
    payload = '{"tasks": [1, 2], "meta": {"tasks": [9]}, "more": [8, 7]}'

    for chunks in ([payload], list(payload)):
        assert list(model.tasks_from_chunks(chunks)) == [Score(root=1), Score(root=2)]


def test_tasks_from_chunks_raises_when_stream_ends_inside_string_item() -> None:
    from instructor.v2.core.errors import IncompleteOutputException

    model = cast(Any, IterableModel(Label))
    received = []
    with pytest.raises(IncompleteOutputException):
        for item in model.tasks_from_chunks(['{"tasks": ["done", "cut \\" here']):
            received.append(item)

    assert received == [Label(root="done")]
