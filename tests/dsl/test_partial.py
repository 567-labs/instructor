"""Contracts shared by complete schemas, optional schemas and streaming snapshots."""

from __future__ import annotations

import json
from enum import Enum
from typing import Any, Literal

import pytest
from hypothesis import given, strategies as st
from jiter import from_json
from pydantic import (
    AliasPath,
    BaseModel,
    Field,
    PydanticUserError,
    ValidationError,
    create_model,
    field_validator,
    model_validator,
)

from instructor.dsl.partial import Partial, PartialLiteralMixin, _make_field_optional  # ty: ignore[deprecated]
from tests.coverage._streams import partial_api, stream


class Child(BaseModel):
    b: int


class Row(BaseModel):
    a: int
    b: Child


def test_schema_before_and_after_optionalization():
    def integer(title: str) -> dict:
        return {"type": "integer", "title": title}

    ref = {"$ref": "#/$defs/PartialChild"}
    schema = Partial[Row].model_json_schema()
    assert schema == {
        "$defs": {
            "PartialChild": {
                "type": "object",
                "title": "PartialChild",
                "required": ["b"],
                "properties": {"b": integer("B")},
            }
        },
        "type": "object",
        "title": "PartialRow",
        "required": ["a", "b"],
        "properties": {"a": integer("A"), "b": ref},
    }
    for model in (schema, schema["$defs"]["PartialChild"]):
        del model["required"]
        for name, prop in model["properties"].items():
            nullable = {"default": {} if prop == ref else None, "anyOf": [prop, {"type": "null"}]}
            if "title" in prop:
                nullable["title"] = prop.pop("title")
            model["properties"][name] = nullable
    wrapped = partial_api(Row)
    assert wrapped.get_partial_model().model_json_schema() == schema
    assert vars(wrapped)["_original_model"] is Row
    assert wrapped.get_partial_model() is wrapped.get_partial_model()


def test_unset_fields_and_factories_leave_original_metadata_intact():
    """3f24d013, a3cc27de. Factory and default cannot both be set."""

    class Record(BaseModel):
        name: str
        age: int
        price: float
        active: bool
        status: Literal["active", "inactive"]
        optional: str | None
        items: list[str] = Field(default_factory=list)
        tags: set[str] = Field(default_factory=set)

    from instructor.v2.dsl.partial import MakeFieldsOptional

    partial = partial_api(Record).get_partial_model()
    assert Partial[Record, MakeFieldsOptional].model_json_schema() == partial.model_json_schema()
    for info in Record.model_fields.values():
        _, optional = _make_field_optional(info)
        assert optional is not info
        assert optional.default is optional.default_factory is None
        assert info.is_required() or info.default_factory in (list, set)
    empty = dict.fromkeys(Record.model_fields)
    for data in ({}, {"name": "Jo"}, {"name": "John", "age": 25}, {"items": ["a", "b"]}):
        assert partial.model_validate(data).model_dump() == empty | data


class Status(str, Enum):
    ACTIVE = "active"


@pytest.mark.parametrize(
    ("annotation", "values"),
    [
        (Literal["active", "inactive"], ["active", "inactive"]),
        (Status, [Status.ACTIVE]),
        (Literal["on"] | None, ["on"]),
        (Literal["yes"] | int, ["yes", 42]),
        (str | int, ["hello", 42]),
        (Literal["a", "b"] | Literal["x", "y"], list("abxy")),
        (list[Literal["admin", "user"]], [["admin", "user"]]),
    ],
)
def test_optional_validation_keeps_literal_enum_and_union_constraints(annotation, values):
    with pytest.warns(DeprecationWarning, match="PartialLiteralMixin") as seen:

        class Legacy(BaseModel, PartialLiteralMixin):  # ty: ignore[deprecated]
            pass

        model = create_model("Choice", __base__=Legacy, value=(annotation, ...))
    assert [w.filename for w in seen] == [__file__]
    partial = partial_api(model).get_partial_model()

    def read(data):
        return partial.model_validate(data).model_dump()["value"]

    assert read(from_json(b'{"value":"unfinished', partial_mode=True)) is None
    for value in values:
        assert read({"value": value}) == value
    if isinstance(values[0], list):
        assert read(from_json(b'{"value":["admin","u', partial_mode=True)) == ["admin"]
    if annotation != str | int:
        with pytest.raises(ValidationError):
            read(from_json(b'{"value":"unfinished', partial_mode="trailing-strings"))


class Cat(BaseModel):
    species: Literal["cat"]
    meows: int


class Dog(BaseModel):
    species: Literal["dog"]
    barks: int


def test_discriminator_requires_a_non_nullable_literal():
    class Discriminated(BaseModel):
        animal: Cat | Dog = Field(discriminator="species")

    class Plain(BaseModel):
        animal: Cat | Dog
        group: list[Cat | Dog]

    with pytest.raises(PydanticUserError, match="Literal"):
        partial_api(Discriminated).get_partial_model()

    plain = (
        partial_api(Plain)
        .get_partial_model()
        .model_validate({"animal": {"species": "cat", "meows": 5}, "group": [{"species": "dog"}, {"species": "cat"}]})
    )
    assert isinstance(plain.animal, Cat)
    assert [animal.species for animal in plain.group] == ["dog", "cat"]


class Person(BaseModel):
    kind: Literal["Person"] = "Person"
    name: str
    age: int | str
    email: str | None


class Address(BaseModel):
    city: str
    number: int


class Book(BaseModel):
    home: Address | None = None
    first: Address = Field(validation_alias=AliasPath("payload", "rows", 0))
    items: list[Address]
    by_name: dict[str, Address]
    nested: list[dict[str, Address]]


class TestSnapshots:
    async def test_whitespace(self, asynchronous):
        chunks = ["\n", "\t", " ", "\0", '{"a":42,"b":{"b":1}}']
        assert [v.model_dump() async for v in stream(Row, chunks, asynchronous)] == [
            *[{"a": None, "b": {"b": None}}] * 4,
            {"a": 42, "b": {"b": 1}},
        ]

    async def test_missing_is_distinct_from_null(self, asynchronous):
        chunks = ['{"name":"Jo', 'hn","age":25,"email":null}']
        first, final = [v async for v in stream(Person, chunks, asynchronous)]
        assert (first.kind, first.name, first.age) == ("Person", "Jo", None)
        assert type(final) is Person
        assert final == Person(name="John", age=25, email=None)
        for missing in ("age", "email"):
            invalid = final.model_dump_json(exclude={missing})
            with pytest.raises(ValidationError, match=missing):
                _ = [v async for v in stream(Person, [invalid], asynchronous)]

    async def test_validators_only_run_after_closure(self, asynchronous):
        seen = []

        class Task(BaseModel):
            status: Literal["active", "inactive"]
            priority: Literal["high", "low"]

            @model_validator(mode="after")
            def check_priority(self):
                seen.append(1)
                if self.status == "active" and self.priority != "high":
                    raise ValueError("Active tasks must have high priority")
                return self

            @model_validator(mode="after")
            def record(self):
                seen.append(2)
                return self

        result = stream(Task, ['{"status":"act', 'ive","priority":"high"}'], asynchronous)
        first = await anext(result)
        assert (first.status, first.priority, seen) == ("act", None, [])
        final = await anext(result)
        assert (final.status, final.priority, seen) == ("active", "high", [1, 2])
        await result.aclose()
        invalid = '{"status":"active","priority":"low"}'
        with pytest.raises(ValidationError, match="high priority"):
            await anext(stream(Task, [invalid], asynchronous))
        with pytest.raises(ValidationError, match="high priority"):
            partial_api(Task).get_partial_model().model_validate_json(invalid)

    async def test_models_keep_their_type_inside_containers(self, asynchronous):
        """704d0de3, 536d7686, 934c7281. Access every trailing item by attribute."""
        x = {"city": "NYC", "number": "42"}
        data = {"payload": {"rows": [x]}, "items": [x, x], "by_name": {"a": x}, "nested": [{"b": x, "c": x}]}
        raw = json.dumps(data)
        cut = raw.rindex("NYC") + 1
        first = await anext(stream(Book, [raw[:cut]], asynchronous))
        assert first.home is None
        for closed in [first.first, *first.items, first.by_name["a"], first.nested[0]["b"]]:
            assert closed == Address(city="NYC", number=42)
        assert isinstance(first.nested[0]["c"], Address)
        assert first.nested[0]["c"].city == "N"
        open_home = await anext(stream(Book, ['{"home":{"city":"NYC","number":42'], asynchronous))
        assert isinstance(open_home.home, Address) and open_home.home.number == 42
        open_list = await anext(stream(Book, ['{"items":[{"city":"NY'], asynchronous))
        assert open_list.items[-1].city == "NY"


class TextPayload(BaseModel):
    text: str
    labels: dict[str, str]


@pytest.mark.parametrize("escaped", [False, True])
@pytest.mark.parametrize("size", [1, 3, 1000])
async def test_control_characters(asynchronous: bool, escaped: bool, size: int):
    c0 = "".join(map(chr, range(32)))
    c1 = "".join(map(chr, range(127, 160)))
    expected = TextPayload(text=c0 if escaped else "", labels={c1: c1})
    raw = json.dumps(expected.model_dump(), ensure_ascii=escaped)
    if not escaped:
        raw = raw.replace('""', '"' + c0 + '"', 1)
    raw = "{" + c1 + raw[1:]
    chunks = [raw[i : i + size] for i in range(0, len(raw), size)]
    values = [v async for v in stream(TextPayload, chunks, asynchronous)]
    assert len(values) == len(chunks)
    assert values[-1] == expected


class Kind(Enum):
    FOLDER = "folder"
    FILE = "file"
    LINK = "link"


class Permission(BaseModel):
    level: Literal["admin", "read"]


class Node(BaseModel):
    name: str
    kind: Kind
    size: int | None = None
    children: list[Node] | None = None
    target: Node | None = None
    permissions: list[Permission] | None = None
    metadata: dict[str, str] | None = None

    @field_validator("name")
    @classmethod
    def check_name(cls, value):
        if "/" in value:
            raise ValueError("Invalid name")
        return value

    @model_validator(mode="after")
    def check_kind(self):
        if self.kind is Kind.FILE and self.children:
            raise ValueError("File with children")
        if self.kind is Kind.FOLDER and self.size is not None:
            raise ValueError("Folder with size")
        if self.kind is Kind.LINK and not self.target:
            raise ValueError("Link without target")
        return self


node = partial_api(Node).get_partial_model()


@given(st.lists(st.sampled_from(["folder", "link"]), max_size=10), st.integers(0, 10000))
def test_recursive_optional_schema_matches_original(parents: list[str], size: int):
    """177f2d32, 934c7281. Repeated self references terminate and keep validators."""
    leaf = {"kind": "file", "name": "report", "size": size}
    data: dict[str, Any] = leaf
    for parent in parents:
        children = {"target": data} if parent == "link" else {"children": [leaf, data]}
        data = {"name": parent, "kind": parent, **children}
    data["permissions"] = [{"level": "admin"}]
    result = node.model_validate(data)
    assert result.model_dump() == Node.model_validate(data).model_dump()
    for parent in reversed(parents):
        if parent == "link":
            assert result.target
            result = result.target
        else:
            assert result.children
            result = result.children[-1]
    assert result.kind is Kind.FILE and result.size == size and result.children is None


def test_recursive_and_mutually_recursive_types():
    class Paragraph(BaseModel):
        text: str

    class Section(BaseModel):
        children: list[Paragraph | Section]
        owner: Author | None = None

    class Author(BaseModel):
        name: str
        section: Section | None = None

    Section.model_rebuild()
    data = {"children": [{"text": "intro"}, {"children": [{"children": []}]}], "owner": {"name": "Alice"}}
    section = partial_api(Section).get_partial_model().model_validate(data)
    assert isinstance(section.children[0], Paragraph)
    assert isinstance(section.children[1], Section)
    assert isinstance(section.children[1].children[0], Section)
    assert section.owner is not None and section.owner.name == "Alice"
    author = partial_api(Author).get_partial_model().model_validate({"name": "Jo"})
    assert author.name == "Jo" and author.section is None
    for invalid in ({"name": "x/y"}, {"kind": "link"}, {"kind": "folder", "size": 1}):
        with pytest.raises(ValidationError):
            node.model_validate(invalid)
