"""Keep descriptions in dynamic model schemas and provider prompts."""

from contextlib import nullcontext

import pytest
from hypothesis import given, strategies as st
from pydantic import Field, create_model

from instructor import Mode, openai_schema
from instructor.processing.response import handle_response_model
from instructor.v2.core.mode import reset_deprecated_mode_warnings
from instructor.v2.providers.openai.schema import generate_openai_schema


@given(st.text(max_size=20), st.text(max_size=20))
def test_dynamic_models_preserve_required_fields_and_descriptions(name, age):
    """7a90b13e, 5d7b1a4e, 5cdf620f. A factory is optional even when it produces no JSON default."""
    user = create_model(
        "User",
        name=(str, Field(description=name)),
        age=(int, Field(description=age)),
        title=(str, name),
        likes=(list[str], Field(default_factory=list)),
    )
    declaration = generate_openai_schema(user)
    assert "User" in declaration["description"]
    params = declaration["parameters"]
    assert params["required"] == ["age", "name"] and "title" not in params
    assert params["properties"]["title"]["default"] == name
    schema = openai_schema(user).model_json_schema()
    assert schema == user.model_json_schema()
    assert schema["required"] == ["name", "age"]
    for key, text in (("name", name), ("age", age)):
        field = schema["properties"][key]
        assert field["description"] == text and "default" not in field


@pytest.mark.parametrize("mode", [Mode.ANTHROPIC_JSON, Mode.JSON, Mode.MD_JSON, Mode.GEMINI_JSON, Mode.VERTEXAI_JSON])
@pytest.mark.parametrize("options", [{}, {"system": "你是一个AI助手"}])
def test_schema_prompts_retain_unescaped_unicode(mode, options):
    user = create_model("User", name=(str, Field(description="用户的名字")), age=(int, Field(description="用户的年龄")))
    warn = nullcontext() if mode in (Mode.JSON, Mode.MD_JSON) else pytest.warns(DeprecationWarning, match=mode.name)
    reset_deprecated_mode_warnings()
    with warn:
        _, request = handle_response_model(
            user, mode=mode, messages=[{"role": "user", "content": "张三 20岁"}], **options
        )
    reset_deprecated_mode_warnings()
    if mode in (Mode.GEMINI_JSON, Mode.VERTEXAI_JSON):
        schema = request["config"].response_schema.model_json_schema()
        assert request["contents"][0].parts[0].text == "张三 20岁"
        prompt = str(schema)
    else:
        prompt = str(request["system" if mode == Mode.ANTHROPIC_JSON else "messages"])
    assert "用户的名字" in prompt and "用户的年龄" in prompt
