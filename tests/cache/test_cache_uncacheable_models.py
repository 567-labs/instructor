"""A `cache=` that silently never fills.

`load_cached_response` rebuilds a cached value with
`response_model.model_validate_json`, so only a Pydantic result can be stored.
`list[User]`, `Iterable[User]` and `str` come back from the retry loop as a
`ListResponse` or a plain scalar, and the old store path skipped them without a
word: the call succeeded, the cache stayed empty, and every request went to the
provider again. These tests pin the warning that says so.

Pydantic models whose JSON dump cannot be validated back into the same model
(excluded fields, custom serializers, secret types) are skipped the same way,
so a cache hit never raises or returns different data.
"""

import json
import logging
from datetime import date
from typing import Annotated, Any, Literal, Union, cast

import pytest

from openai.types.chat import ChatCompletion
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_message import ChatCompletionMessage
from openai.types.chat.chat_completion_message_function_tool_call import (
    ChatCompletionMessageFunctionToolCall,
    Function,
)
from openai.types.completion_usage import CompletionUsage
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationInfo,
    field_serializer,
    field_validator,
    model_validator,
)

from instructor.cache import AutoCache, load_cached_response, store_cached_response
from instructor.v2.core.mode import Mode
from instructor.v2.core.patch import patch
from instructor.v2.core.providers import Provider

LOGGER_NAME = "instructor.v2"


class User(BaseModel):
    name: str
    age: int


def _completion(payload: dict, tool_name: str = "User") -> ChatCompletion:
    return ChatCompletion(
        id="chatcmpl-fake",
        created=0,
        model="gpt-4o-mini",
        object="chat.completion",
        choices=[
            Choice(
                finish_reason="stop",
                index=0,
                message=ChatCompletionMessage(
                    role="assistant",
                    content=None,
                    tool_calls=[
                        ChatCompletionMessageFunctionToolCall(
                            id="call_1",
                            type="function",
                            function=Function(
                                name=tool_name,
                                arguments=json.dumps(payload),
                            ),
                        )
                    ],
                ),
            )
        ],
        usage=CompletionUsage(completion_tokens=5, prompt_tokens=10, total_tokens=15),
    )


def _create(payload: dict, tool_name: str = "User"):
    calls: list[int] = []

    def fake_create(*_args, **_kwargs):
        calls.append(1)
        return _completion(payload, tool_name=tool_name)

    return patch(create=fake_create, mode=Mode.TOOLS, provider=Provider.OPENAI), calls


def _messages() -> list[dict]:
    return [{"role": "user", "content": "hi"}]


def test_cache_warns_when_a_list_response_model_cannot_be_stored(caplog):
    create, calls = _create({"tasks": [{"name": "Alice", "age": 30}]})
    cache = AutoCache(maxsize=10)

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        first = create(messages=_messages(), response_model=list[User], cache=cache)
        second = create(messages=_messages(), response_model=list[User], cache=cache)

    assert [u.name for u in first] == ["Alice"]
    assert [u.name for u in second] == ["Alice"]
    # The list result is not storable, so the provider is still called twice.
    assert len(calls) == 2
    assert len(cache._cache) == 0

    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    # str(list[User]) is module-qualified inside the test module, so match the
    # shape rather than the exact name.
    assert any("list[" in message and "User]" in message for message in warnings), (
        warnings
    )
    assert any("ListResponse" in message for message in warnings), warnings


def test_cache_warns_when_a_scalar_response_model_cannot_be_stored(caplog):
    create, calls = _create({"content": "hello"}, tool_name="Response")
    cache = AutoCache(maxsize=10)

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        create(messages=_messages(), response_model=str, cache=cache)

    assert len(calls) == 1
    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert any("str" in message for message in warnings), warnings


def test_cache_still_stores_a_pydantic_result_without_warning(caplog):
    create, calls = _create({"name": "Alice", "age": 30})
    cache = AutoCache(maxsize=10)

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        first = create(messages=_messages(), response_model=User, cache=cache)
        second = create(messages=_messages(), response_model=User, cache=cache)

    assert first.name == second.name == "Alice"
    assert len(calls) == 1, "the second call should have come from the cache"
    assert len(cache._cache) == 1

    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert not any("Caching is not supported" in message for message in warnings)


@pytest.mark.asyncio
async def test_async_scalar_cache_warning_contains_only_types(caplog):
    async def fake_create(**_kwargs):
        return _completion({"content": "private-result"}, "Response")

    create = patch(create=fake_create, mode=Mode.TOOLS, provider=Provider.OPENAI)
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        result = await create(
            messages=_messages(), response_model=cast(Any, str), cache=AutoCache()
        )
    assert result == "private-result"
    messages = [
        record.getMessage() for record in caplog.records if record.name == LOGGER_NAME
    ]
    assert any(
        "str" in message and "Caching is not supported" in message
        for message in messages
    )
    assert all("private-result" not in message for message in messages)


class Reasoned(BaseModel):
    # The chain-of-thought pattern from docs/concepts/fields.md.
    chain_of_thought: str = Field(exclude=True)
    answer: int


class ReasonedWithDefault(BaseModel):
    chain_of_thought: str = Field(default="", exclude=True)
    answer: int


class Credentials(BaseModel):
    token: SecretStr


class Formatted(BaseModel):
    when: date

    @field_serializer("when")
    def _format(self, value: date) -> str:
        return value.strftime("%d/%m/%Y")


class Quoted(BaseModel):
    count: int

    @field_serializer("count")
    def _quote(self, value: int) -> str:
        # Valid input in lax mode only.
        return str(value)


class Bounded(BaseModel):
    value: int

    @field_validator("value")
    @classmethod
    def _within_limit(cls, value: int, info: ValidationInfo) -> int:
        # Without a context this raises TypeError, not a ValidationError.
        if value > cast(dict[str, int], info.context)["limit"]:
            raise ValueError("value exceeds limit")
        return value


@pytest.mark.parametrize(
    "original",
    [
        pytest.param(Reasoned(chain_of_thought="2 + 2", answer=4), id="excluded-field"),
        pytest.param(
            ReasonedWithDefault(chain_of_thought="2 + 2", answer=4),
            id="excluded-field-with-default",
        ),
        pytest.param(Credentials(token=SecretStr("s3cr3t")), id="secret"),
        pytest.param(Formatted(when=date(2024, 5, 1)), id="field-serializer"),
    ],
)
def test_cache_skips_models_that_do_not_round_trip(original: BaseModel, caplog) -> None:
    cache = AutoCache()

    with caplog.at_level(logging.WARNING, logger="instructor.cache"):
        store_cached_response(cache, "entry", original)

    assert load_cached_response(cache, "entry", type(original)) is None
    assert "Caching is not supported" in caplog.text


def test_cached_chain_of_thought_model_does_not_break_later_calls() -> None:
    create, calls = _create(
        {"chain_of_thought": "2 + 2", "answer": 4}, tool_name="Reasoned"
    )
    cache = AutoCache(maxsize=10)

    first = create(messages=_messages(), response_model=Reasoned, cache=cache)
    second = create(messages=_messages(), response_model=Reasoned, cache=cache)

    assert first.chain_of_thought == second.chain_of_thought == "2 + 2"
    assert first.answer == second.answer == 4
    assert len(calls) == 2
    assert len(cache._cache) == 0


@pytest.mark.asyncio
async def test_async_cached_chain_of_thought_model_does_not_break_later_calls() -> None:
    calls: list[int] = []

    async def fake_create(**_kwargs):
        calls.append(1)
        return _completion({"chain_of_thought": "2 + 2", "answer": 4}, "Reasoned")

    create = patch(create=fake_create, mode=Mode.TOOLS, provider=Provider.OPENAI)
    cache = AutoCache(maxsize=10)

    first = await create(messages=_messages(), response_model=Reasoned, cache=cache)
    second = await create(messages=_messages(), response_model=Reasoned, cache=cache)

    assert first.chain_of_thought == second.chain_of_thought == "2 + 2"
    assert len(calls) == 2
    assert len(cache._cache) == 0


def test_cache_checks_round_trip_with_the_request_strictness() -> None:
    create, calls = _create({"count": 3}, tool_name="Quoted")
    cache = AutoCache(maxsize=10)

    create(messages=_messages(), response_model=Quoted, cache=cache)
    second = create(messages=_messages(), response_model=Quoted, cache=cache)

    assert second.count == 3
    assert len(calls) == 2


def test_cache_stores_lax_round_trips_for_non_strict_requests() -> None:
    create, calls = _create({"count": 3}, tool_name="Quoted")
    cache = AutoCache(maxsize=10)

    create(messages=_messages(), response_model=Quoted, cache=cache, strict=False)
    second = create(
        messages=_messages(), response_model=Quoted, cache=cache, strict=False
    )

    assert second.count == 3
    assert len(calls) == 1, "the second call should have come from the cache"


def test_cache_checks_round_trip_with_the_request_context() -> None:
    create, calls = _create({"value": 3}, tool_name="Bounded")
    cache = AutoCache(maxsize=10)
    context = {"limit": 10}

    create(messages=_messages(), response_model=Bounded, cache=cache, context=context)
    second = create(
        messages=_messages(), response_model=Bounded, cache=cache, context=context
    )

    assert second.value == 3
    assert len(calls) == 1, "the second call should have come from the cache"


def test_cache_store_skips_instead_of_raising_from_validators() -> None:
    cache = AutoCache()
    model = Bounded.model_validate({"value": 3}, context={"limit": 10})

    store_cached_response(cache, "entry", model)

    assert len(cache._cache) == 0


class ReasonedWithEq(BaseModel):
    chain_of_thought: str = Field(exclude=True)
    answer: int

    def __eq__(self, other: object) -> bool:
        # A user __eq__ that assumes the other operand is an instance.
        return self.answer == cast(Any, other).answer


class _Ambiguous:
    def __bool__(self) -> bool:
        raise ValueError("The truth value of an array is ambiguous")


class AmbiguousEq(BaseModel):
    answer: int

    def __eq__(self, other: object) -> bool:  # noqa: ARG002
        # Like comparing NumPy arrays: the result has no truth value.
        return cast(bool, _Ambiguous())


class RaisingEq(BaseModel):
    answer: int

    def __eq__(self, other: object) -> bool:  # noqa: ARG002
        raise RuntimeError("cannot compare")


class _Opaque:
    pass


class WithHandle(BaseModel):
    answer: int
    handle: Any = Field(default_factory=_Opaque)


@pytest.mark.parametrize(
    ("response_model", "payload"),
    [
        pytest.param(
            ReasonedWithEq,
            {"chain_of_thought": "2 + 2", "answer": 4},
            id="eq-without-none-check",
        ),
        pytest.param(AmbiguousEq, {"answer": 4}, id="ambiguous-eq"),
        pytest.param(RaisingEq, {"answer": 4}, id="raising-eq"),
        pytest.param(WithHandle, {"answer": 4}, id="unserializable-field"),
    ],
)
def test_cache_store_never_fails_a_completed_request(
    response_model: Any, payload: dict
) -> None:
    create, calls = _create(payload, tool_name=response_model.__name__)
    cache = AutoCache(maxsize=10)

    first = create(messages=_messages(), response_model=response_model, cache=cache)
    second = create(messages=_messages(), response_model=response_model, cache=cache)

    assert first.answer == second.answer == 4
    assert len(calls) == 2
    assert len(cache._cache) == 0


class Cat(BaseModel):
    kind: Literal["cat"] = "cat"
    meow: str


class Dog(BaseModel):
    kind: Literal["dog"] = "dog"
    bark: str


def _checked(cat: Cat) -> Cat:
    return cat


@pytest.mark.parametrize(
    "response_model",
    [
        pytest.param(Union[Cat, Dog], id="union"),
        pytest.param(Annotated[Cat, AfterValidator(_checked)], id="annotated"),
    ],
)
def test_cache_skips_results_that_differ_from_the_response_model(
    response_model: Any,
) -> None:
    create, calls = _create(
        {"content": {"kind": "cat", "meow": "nya"}}, tool_name="Response"
    )
    cache = AutoCache(maxsize=10)

    first = create(messages=_messages(), response_model=response_model, cache=cache)
    second = create(messages=_messages(), response_model=response_model, cache=cache)

    assert first == second == Cat(meow="nya")
    assert len(calls) == 2
    assert len(cache._cache) == 0


class Animal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: str

    @model_validator(mode="after")
    def _specialize(self) -> "Animal":
        if self.kind == "fox" and not isinstance(self, Fox):
            return Fox(kind="fox", tail="fluffy")
        return self


class Fox(Animal):
    tail: str


def test_cache_skips_results_of_a_subclass_of_the_response_model() -> None:
    create, calls = _create({"kind": "fox"}, tool_name="Animal")
    cache = AutoCache(maxsize=10)

    first = create(messages=_messages(), response_model=Animal, cache=cache)
    second = create(messages=_messages(), response_model=Animal, cache=cache)

    assert isinstance(first, Fox) and isinstance(second, Fox)
    assert len(calls) == 2
    assert len(cache._cache) == 0


def test_public_store_forwards_the_validation_options() -> None:
    cache = AutoCache()
    bounded = Bounded.model_validate({"value": 3}, context={"limit": 10})

    store_cached_response(cache, "bounded", bounded, context={"limit": 10})
    store_cached_response(cache, "lax", Quoted(count=3), strict=False)
    store_cached_response(cache, "strict", Quoted(count=3), strict=True)
    store_cached_response(cache, "cat", Cat(meow="nya"), response_model=Dog)

    restored = load_cached_response(cache, "bounded", Bounded, context={"limit": 10})
    assert restored == bounded
    assert load_cached_response(cache, "lax", Quoted, strict=False) == Quoted(count=3)
    assert load_cached_response(cache, "strict", Quoted, strict=True) is None
    assert load_cached_response(cache, "cat", Dog) is None
