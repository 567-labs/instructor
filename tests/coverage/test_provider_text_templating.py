"""Hoisted system turns and transparent text envelopes (6326800b, c9246bae, 35ec30c2)."""

from copy import deepcopy

import pytest
from hypothesis import given, strategies as st

from instructor import Message, Mode, Provider
from instructor.v2.core.registry import mode_registry
from instructor.v2.core.templating import handle_templating
from tests._models import User, turn


@pytest.mark.parametrize(
    ("provider", "kind"),
    [
        (Provider.OPENAI, "input_text"),
        (Provider.AZURE_OPENAI, "input_text"),
        (Provider.ANTHROPIC, "text"),
        (Provider.BEDROCK, None),
    ],
)
@given(value=st.text(alphabet=" {}@123ABé🦊", max_size=24))
def test_templates_edit_only_known_text_blocks(provider: Provider, kind: str | None, value: str) -> None:
    """6326800b, 757acf18. Render only the text slots recognized by each provider."""
    block = {"text": "Hi {{ name }}", "cache_control": {"type": "ephemeral"}}
    if kind:
        block["type"] = kind
    opaque = [
        {"type": "tool_result", "text": "{{ secret }}"},
        {"type": "input_image", "image_url": "{{ secret }}"},
        {"type": "function_call", "arguments": "{{ secret }}"},
        {"document": {"name": "{{ secret }}"}},
    ]
    req = {"messages": turn([block, *opaque])}
    original = deepcopy(req)
    ctx = {"name": value}
    expected = [{**block, "text": "Hi " + value}, *opaque]
    assert handle_templating(req, Mode.TOOLS, provider, ctx)["messages"][0]["content"] == expected
    if provider in (Provider.ANTHROPIC, Provider.BEDROCK):
        assert handle_templating({"system": [block, *opaque]}, Mode.TOOLS, provider, ctx)["system"] == expected
        assert handle_templating({"system": block["text"]}, Mode.TOOLS, provider, ctx)["system"] == "Hi " + value
    assert req == original


def test_bedrock_renders_native_blocks_after_hoisting_system() -> None:
    point = {"cachePoint": {"type": "default"}}
    system = {"role": "system", "content": "Classify {{ topic }}"}
    req = {"messages": [system, *turn([{"type": "text", "text": "{{ topic }}"}, point])]}
    original = deepcopy(req)
    handler = mode_registry.get_handlers(Provider.BEDROCK, Mode.TOOLS).request_handler
    _, options = handler(response_model=None, kwargs=req)
    result = handle_templating(options, Mode.BEDROCK_TOOLS, context={"topic": "snow"})
    assert result["system"] == [{"text": "Classify snow"}]
    assert result["messages"][0]["content"] == [{"text": "snow"}, point]
    assert req == original


@pytest.mark.parametrize(
    "provider,mode,following",
    [
        (Provider.OPENAI, Mode.JSON, []),
        (Provider.OPENAI, Mode.MD_JSON, []),
        (Provider.WRITER, Mode.MD_JSON, turn("Return Ada, age 37")),
    ],
)
@pytest.mark.parametrize("prompt", [None, "Extract users.", [{"type": "text", "text": "Extract users."}]])
def test_json_prompts_preserve_system_text_and_add_schema(provider, mode, following, prompt):
    turns: list[Message] = [{"role": "system", "content": prompt}, *following] if prompt else []
    handler = mode_registry.get_handlers(provider, mode)
    model, request = handler.request_handler(User, {"messages": turns})
    assert model is not None
    assert issubclass(model, User)
    first, *rest = request["messages"]
    assert first["role"] == "system"
    text = first["content"][0]["text"] if isinstance(prompt, list) else first["content"]
    assert all(fragment in text for fragment in ("json_schema", "User", '"age"', '"name"'))
    assert text.startswith("Extract users.\n\n") == bool(prompt)
    if mode is not Mode.MD_JSON:
        return
    [last] = rest
    content = last["content"]
    assert last["role"] == "user"
    assert "```json codeblock" in (content[-1]["text"] if isinstance(content, list) else content)
