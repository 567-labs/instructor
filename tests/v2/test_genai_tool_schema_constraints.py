"""GenAI TOOLS keeps the JSON schema keywords that Gemini's Schema supports."""

from __future__ import annotations

from typing import Literal

import pytest
from pydantic import BaseModel, Field

genai = pytest.importorskip("google.genai")

from instructor.v2.providers.gemini.utils import (  # noqa: E402
    map_to_gemini_function_schema,
    map_to_genai_schema,
)
from instructor.v2.providers.genai.handlers import GenAIToolsHandler  # noqa: E402


class Search(BaseModel):
    kind: Literal["search"]
    query: str = Field(min_length=3, max_length=50, pattern=r"^\w")
    limit: int = Field(ge=1, le=20)


class Lookup(BaseModel):
    kind: Literal["lookup"]
    ids: list[int] = Field(min_length=1, max_length=5)
    score: float | None = Field(default=None, ge=0, le=1)


class Action(BaseModel):
    action: Search | Lookup


def _parameters(model: type[BaseModel]) -> dict:
    _, request = GenAIToolsHandler().prepare_request(
        model, {"messages": [{"role": "user", "content": "hi"}]}
    )
    (tool,) = request["config"].tools
    (declaration,) = tool.function_declarations
    return declaration.parameters.model_dump(exclude_none=True, mode="json")


def test_genai_tools_keep_string_number_and_array_constraints() -> None:
    search = _parameters(Search)["properties"]
    assert search["query"]["min_length"] == 3
    assert search["query"]["max_length"] == 50
    assert search["query"]["pattern"] == r"^\w"
    assert search["limit"]["minimum"] == 1
    assert search["limit"]["maximum"] == 20

    lookup = _parameters(Lookup)["properties"]
    assert lookup["ids"]["min_items"] == 1
    assert lookup["ids"]["max_items"] == 5
    assert lookup["score"]["nullable"] is True
    assert lookup["score"]["minimum"] == 0
    assert lookup["score"]["maximum"] == 1


class TaggedAction(BaseModel):
    action: Search | Lookup = Field(discriminator="kind")


class ActionList(BaseModel):
    actions: list[Search | Lookup]


class Positive(BaseModel):
    value: int = Field(gt=0)


class Named(BaseModel):
    name: str


class Either(BaseModel):
    item: Positive | Named


@pytest.mark.parametrize(
    ("model", "path"),
    [
        pytest.param(Action, ("action",), id="union"),
        pytest.param(TaggedAction, ("action",), id="discriminated-union"),
        pytest.param(ActionList, ("actions", "items"), id="list-of-union"),
    ],
)
def test_genai_tools_keep_literal_discriminators(
    model: type[BaseModel], path: tuple[str, ...]
) -> None:
    node = _parameters(model)["properties"]
    for key in path:
        node = node[key]

    assert [member["properties"]["kind"]["enum"] for member in node["any_of"]] == [
        ["search"],
        ["lookup"],
    ]


def test_genai_tools_drop_unsupported_keywords_inside_unions() -> None:
    members = _parameters(Either)["properties"]["item"]["any_of"]

    assert members[0]["properties"]["value"] == {"type": "INTEGER"}
    assert members[1]["properties"]["name"] == {"type": "STRING"}


def test_legacy_gemini_function_schema_is_unchanged() -> None:
    schema = map_to_gemini_function_schema(Search.model_json_schema())

    assert schema["properties"]["kind"] == {"type": "string"}
    assert schema["properties"]["limit"] == {"type": "integer"}


def test_map_to_genai_schema_leaves_unsupported_keywords_out() -> None:
    class Bounds(BaseModel):
        value: float = Field(gt=0, lt=1)

    schema = map_to_genai_schema(Bounds.model_json_schema())

    assert schema.model_dump(exclude_none=True, mode="json")["properties"] == {
        "value": {"type": "NUMBER"}
    }
