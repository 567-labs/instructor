"""Each request carries the complete schema once, even with a multimodal system turn."""

import json
from copy import deepcopy
from typing import Any

import pytest
from hypothesis import given, settings, strategies as st
from pydantic import BaseModel, Field

from instructor.v2.core.providers import Mode, Provider
from instructor.v2.core.registry import mode_registry


class Color(BaseModel):
    title: str = Field(description="好きな色")


class Answer(BaseModel):
    favorite_color: Color


IMAGE = {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
SCHEMA = json.dumps(Answer.model_json_schema(), ensure_ascii=False, indent=2)
PAIRS = [(Provider.OPENAI, Mode.JSON)] + [
    (p, Mode.MD_JSON) for p in (Provider.OPENAI, Provider.WRITER, Provider.MISTRAL, Provider.XAI)
]


@pytest.mark.parametrize(("provider", "mode"), PAIRS)
@pytest.mark.parametrize("shape", ["absent", "string", "none", "empty", "text", "image", "mixed"])
@settings(max_examples=8)
@given(policy=st.text(min_size=1, max_size=50))
def test_one_prompt_preserves_existing_parts(provider, mode, shape, policy):
    """6d72c788, 202f9cb2, 02fcfe3d, ed2a7025, 1e85ddf3, 55887865, 94b7aed9. Include nested definitions without a persona."""
    part = {"type": "text", "text": policy}
    content = {"string": policy, "empty": [], "text": [part], "image": [IMAGE], "mixed": [IMAGE, part]}.get(shape)
    original: list[dict[str, Any]] = [{"role": "user", "content": "hi"}]
    if shape != "absent":
        original.insert(0, {"role": "system", "content": content})
    history = deepcopy(original)
    prepare = mode_registry.get_handlers(provider, mode).request_handler
    options = dict(messages=history, max_tokens=500, temperature=0.7)
    assert prepare(None, options) == (None, options)
    model, request = prepare(Answer, options)
    assert model is Answer
    assert (request["max_tokens"], request["temperature"]) == (500, 0.7)
    assert request["messages"][0]["role"] == "system"
    if mode is Mode.MD_JSON:
        assert "json codeblock" in str(request["messages"][-1]["content"]).lower()
    (system,) = [m["content"] for m in request["messages"] if m["role"] == "system"]
    if isinstance(content, list):
        assert isinstance(system, list)
        assert system[:-1] == [p for p in content if p["type"] != "text"]
        assert system[-1]["type"] == "text"
        system = system[-1]["text"]
    prefix = policy + "\n\n" if shape in ("string", "text", "mixed") else ""
    assert "genius" not in system[len(prefix) :].lower()
    assert system.startswith(prefix + "Return") and system.endswith(SCHEMA) and system.count(SCHEMA) == 1
    assert history == original


@given(st.text(max_size=42), st.booleans())
def test_native_json_schema_replaces_prompt_injection(text, strict):
    """f3af7fbf, 793fd6bb, b14c2d33. Native JSON and tools preserve a real field named title."""
    turns = [{"role": "system", "content": text}]
    prepare = mode_registry.get_handlers(Provider.OPENAI, Mode.JSON_SCHEMA).request_handler
    spec = prepare(Answer, {"messages": turns, "strict": strict})[1]
    format_ = spec["response_format"]
    assert spec["messages"] == [{"role": "system", "content": text}]
    assert (format_["type"], format_["json_schema"]["name"]) == ("json_schema", "Answer")
    tools = mode_registry.get_handlers(Provider.OPENAI, Mode.TOOLS).request_handler
    tool = tools(Answer, {"strict": strict})[1]["tools"][0]["function"]
    assert tool["parameters"]["$defs"] == format_["json_schema"]["schema"]["$defs"]
    assert tool["parameters"]["$defs"]["Color"]["required"] == ["title"]


@given(st.text(max_size=42))
def test_anthropic_hoists_one_readable_schema(policy):
    """09abebca, 02fcfe3d. The Messages system prompt includes a readable Unicode schema."""
    prepare = mode_registry.get_handlers(Provider.ANTHROPIC, Mode.JSON).request_handler
    blocks = prepare(Answer, {"system": policy, "messages": []})[1]["system"]
    prompt = blocks[-1]["text"]
    assert "responsd" not in prompt and prompt.startswith("Return") and prompt.endswith(SCHEMA)
    assert sum(block["text"].count(SCHEMA) for block in blocks) == 1
    if policy:
        assert blocks[0]["text"] == policy
