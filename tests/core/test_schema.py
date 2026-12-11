"""Provider declarations preserve Pydantic's schema, constraints, and defaults."""

from collections import OrderedDict
from datetime import date, datetime, time
from decimal import Decimal
from typing import Annotated, Any, Literal, Optional, Union
from uuid import UUID

from hypothesis import example, given, strategies as st
from pydantic import BaseModel, Field, create_model

from instructor import openai_schema
from instructor.processing import schema as legacy
from instructor.processing.function_calls import OpenAISchema, ResponseSchema
from instructor.v2.core import schema as core
from instructor.v2.providers.anthropic.schema import generate_anthropic_schema
from instructor.v2.providers.openai.schema import generate_openai_schema, make_strict_schema
from tests._models import User


class Admin(User):
    organization: str
    email: str


Key = Annotated[str, Field(description="User name", min_length=1)]
Value = Annotated[int, Field(description="User ID", gt=3)]
HINTS = (
    list[Admin | User],
    list[Union[Admin, User]],
    tuple[int, int, int],
    tuple[str, int],
    tuple[str, int, int],
    dict[str, str],
    OrderedDict[str, str],
    OrderedDict[str, Union[float, bool]],
    dict[str, tuple[int, str, bool]],
    list[dict[str, Union[int, str]]],
    Annotated[dict[Key, Value], Field(max_length=1)],
    Optional[str],
    Union[str, None],
    str | None,
    Literal["active", "inactive", "pending"],
    Any,
    datetime,
    date,
    time,
    Decimal,
    UUID,
)


@given(st.lists(st.integers(0, len(HINTS) - 1), max_size=6))
@example(list(range(len(HINTS))))
def test_schema_wrapping_is_lossless_for_combinations_of_python_types(indices):
    fields: dict[str, Any] = {f"field_{i}": (HINTS[n], ...) for i, n in enumerate(indices)}
    model = create_model(
        "Account",
        __base__=Admin,
        display=(str, Field("John Doe", alias="contact")),
        count=(int, Field(30, ge=0, title="Count", description="Items")),
        action=(dict[str, Any] | None, Field(None, description="Action data")),
        **fields,
    )
    assert openai_schema(model).model_json_schema() == model.model_json_schema()


class Profile(BaseModel):
    """A model with a parameter docstring.

    Args:
        name: The full name
        age: Age in years
        tags: A list of tags
    """

    name: str
    age: int = Field(description="Explicit age")
    email: str | None = Field(None, description="Contact address")
    tags: list[str] = Field(default_factory=list)
    attributes: dict[str, str] = Field(default_factory=dict)


def test_legacy_class_properties_and_functions_share_provider_caches():
    assert OpenAISchema is ResponseSchema
    for model in (Profile, openai_schema(Profile)):
        chat = generate_openai_schema(model)
        claude = generate_anthropic_schema(model)
        assert legacy.generate_openai_schema(model) is chat
        assert legacy.generate_anthropic_schema(model) is claude
        if issubclass(model, ResponseSchema):
            assert model.openai_schema is chat and model.anthropic_schema is claude
        raw = model.model_json_schema()
        assert claude["input_schema"] == raw
        assert chat["name"] == claude["name"] == "Profile"
        assert "parameter docstring" in chat["description"] == claude["description"]
        assert chat["parameters"]["required"] == sorted(raw["required"]) == ["age", "name"]
        fields = chat["parameters"]["properties"]
        assert fields["name"]["description"] == "The full name"
        assert fields["tags"]["description"] == "A list of tags"
        assert fields["email"]["description"] == "Contact address"
        assert fields["age"]["description"] == "Explicit age"


def test_strict_projection_changes_neither_root_nor_nested_source_fields():
    class Inner(BaseModel):
        a: str
        b: int | None = None

    class Outer(BaseModel):
        title: str
        inner: Inner
        tags: list[str] | None = None

    assert legacy.make_strict_schema is core.make_strict_schema is make_strict_schema
    raw = Outer.model_json_schema()
    result = make_strict_schema(raw)
    assert raw == Outer.model_json_schema()
    for node, default in ((result, "tags"), (result["$defs"]["Inner"], "b")):
        assert node["type"] == "object" and node["additionalProperties"] is False
        assert node["required"] == list(node["properties"])
        assert "default" not in node["properties"][default]
