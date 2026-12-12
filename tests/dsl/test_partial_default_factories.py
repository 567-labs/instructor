from __future__ import annotations

import json
from typing import Any

import pytest
from hypothesis import example, given, settings, strategies as st
from pydantic import VERSION, BaseModel, Field, ValidationError, field_validator

from tests.coverage._streams import partition, stream

requires_data_factory = pytest.mark.skipif(
    tuple(map(int, VERSION.split(".")[:2])) < (2, 10), reason="Pydantic added data-aware default factories in 2.10"
)


@requires_data_factory
@settings(max_examples=30)
@given(
    quantity=st.none() | st.integers(-999, 999), explicit=st.booleans(), cuts=st.lists(st.integers(0, 35), max_size=6)
)
@example(quantity=21, explicit=False, cuts=[1, 14, 16])
@example(quantity=None, explicit=False, cuts=[1])
@example(quantity=None, explicit=False, cuts=[])
async def test_dependent_defaults_run_once_after_validation(asynchronous, quantity, explicit, cuts):
    """704d0de3. A factory receives validated inputs once or an explicit answer bypasses it."""
    calls = []

    def derive(data):
        calls.append(data["quantity"])
        return 2 * data["quantity"]

    class Order(BaseModel):
        quantity: int = 7
        total: int = Field(default_factory=derive)

        @field_validator("quantity")
        @classmethod
        def add_one(cls, value: int) -> int:
            return value + 1

    data: dict[str, Any] = {} if quantity is None else {"quantity": str(quantity)}
    if explicit:
        data["total"] = 42
    document = json.dumps(data)
    chunks = partition(document, [i % len(document) for i in cuts])
    if cuts and not data:
        chunks[:0] = ["", " "]
    pending = stream(Order, chunks, asynchronous)
    for _ in filter(None, chunks[:-1]):
        snapshot = await anext(pending)
        assert not calls
        if not explicit:
            assert snapshot.total is None
    [final] = [row async for row in pending]
    expected = 7 if quantity is None else quantity + 1
    assert calls == ([] if explicit else [expected])
    assert final.quantity == expected and final.total == (42 if explicit else expected * 2)
    assert final == Order.model_validate(data)


@requires_data_factory
async def test_complete_child_evaluates_default_before_parent(asynchronous: bool) -> None:
    class User(BaseModel):
        email: str
        username: str = Field(default_factory=lambda data: data["email"].split("@")[0])

    class Group(BaseModel):
        user: User
        users: list[User]
        note: str

    chunks = [
        '{"user":{"email":"ali',
        'ce@example.com"},"users":[{"email":"ali',
        'ce@example.com"}],"note":"d',
        'one"}',
    ]
    single, listed, done, final = [obj async for obj in stream(Group, chunks, asynchronous)]
    unfinished = await anext(stream(User, ['{"email":"ali'], asynchronous))
    for user in (unfinished, single.user, listed.users[0]):
        assert user.email == "ali" and user.username is None
    assert listed.user.username == done.users[0].username == "alice"
    assert done.note == "d"
    assert final == Group.model_validate_json("".join(chunks))


async def test_independent_defaults_remain_available(asynchronous: bool) -> None:
    class Envelope(BaseModel):
        note: str
        items: list[str] = Field(default_factory=list)
        metadata: dict[str, str] = Field(default_factory=dict)
        label: str = Field(default_factory=lambda: "ready")
        optional_argument: str = Field(default_factory=lambda value="default": value)
        tags: list[str] = ["initial"]

    outputs = [obj async for obj in stream(Envelope, ["{", '"note":"d', 'one"}'], asynchronous)]
    for obj in outputs:
        assert obj.items == []
        assert obj.metadata == {}
        assert obj.label == "ready"
        assert obj.optional_argument == "default"
        assert obj.tags == ["initial"]
    outputs[0].items.append("changed")
    outputs[0].tags.append("changed")
    assert outputs[1].items == []
    assert outputs[1].tags == ["initial"]


async def test_empty_object_still_requires_mandatory_fields(asynchronous: bool) -> None:
    class Required(BaseModel):
        name: str

    pending = stream(Required, [" ", "{", "}"], asynchronous)
    for _ in range(2):
        assert (await anext(pending)).name is None
    with pytest.raises(ValidationError, match="name"):
        await anext(pending)


async def test_independent_factory_errors_propagate(asynchronous: bool) -> None:
    def fail() -> str:
        raise ValueError("default unavailable")

    class Envelope(BaseModel):
        note: str
        label: str = Field(default_factory=fail)

    with pytest.raises(ValueError, match="default unavailable"):
        await anext(stream(Envelope, ["{"], asynchronous))


@requires_data_factory
async def test_aliased_mapping_children_wait_for_validated_data(asynchronous: bool) -> None:
    calls = []

    def derived(data: dict[str, Any]) -> str:
        calls.append(data["code"])
        return data["code"].upper()

    class Child(BaseModel):
        code: str = Field(alias="wireCode")
        label: str = Field(default_factory=derived)
        metadata: dict = Field(default_factory=dict)

    class Envelope(BaseModel):
        entries: dict[str, list[Child]] = Field(alias="groups")

    chunks = ['{"groups":{"a":[{"wireCode":"ab"', '}],"b":[{"wireCode":"cd"', "}]}}"]
    values = [obj async for obj in stream(Envelope, chunks, asynchronous)]
    first = values[0].entries["a"][0]
    assert isinstance(first, Child)
    assert first.label is None and first.metadata == {}
    assert values[1].entries["a"][0].label == "AB"
    assert values[1].entries["b"][0].label is None
    assert [values[-1].entries[k][0].label for k in ("a", "b")] == ["AB", "CD"]
    assert set(calls) == {"ab", "cd"}
