from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest

from instructor.v2.core.mode import Mode
from instructor.v2.core.providers import Provider
from instructor.v2.core.templating import handle_templating


@pytest.mark.parametrize(
    ("provider", "mode", "text_block", "opaque_block"),
    [
        (
            Provider.OPENAI,
            Mode.RESPONSES_TOOLS,
            {"type": "input_text", "text": "{{ name }}"},
            {"type": "input_image", "image_url": "{{ name }}"},
        ),
        (
            Provider.AZURE_OPENAI,
            Mode.RESPONSES_TOOLS,
            {"type": "input_text", "text": "{{ name }}"},
            {"type": "function_call", "arguments": "{{ name }}"},
        ),
        (
            Provider.ANTHROPIC,
            Mode.TOOLS,
            {"type": "text", "text": "{{ name }}"},
            {"type": "tool_result", "text": "{{ name }}"},
        ),
        (
            Provider.BEDROCK,
            Mode.JSON,
            {"text": "{{ name }}"},
            {"document": {"name": "{{ name }}"}},
        ),
    ],
)
def test_templates_render_only_provider_text_blocks(
    provider: Provider,
    mode: Mode,
    text_block: dict[str, Any],
    opaque_block: dict[str, Any],
) -> None:
    kwargs = {"messages": [{"role": "user", "content": [text_block, opaque_block]}]}
    original = deepcopy(kwargs)

    result = handle_templating(kwargs, mode, provider=provider, context={"name": "Ada"})

    assert result["messages"][0]["content"] == [
        {**text_block, "text": "Ada"},
        opaque_block,
    ]
    assert kwargs == original


@pytest.mark.parametrize(
    ("mode", "text_block", "other_block"),
    [
        (
            Mode.ANTHROPIC_TOOLS,
            {
                "type": "text",
                "text": "{{ name }}",
                "cache_control": {"type": "ephemeral"},
            },
            {"type": "image", "text": "{{ name }}"},
        ),
        (
            Mode.BEDROCK_TOOLS,
            {"text": "{{ name }}"},
            {"cachePoint": {"type": "default"}},
        ),
    ],
)
def test_hoisted_system_blocks_render_without_messages(
    mode: Mode, text_block: dict[str, Any], other_block: dict[str, Any]
) -> None:
    kwargs = {"system": [text_block, other_block]}
    original = deepcopy(kwargs)

    result = handle_templating(kwargs, mode, context={"name": "Ada"})

    assert result["system"] == [{**text_block, "text": "Ada"}, other_block]
    assert kwargs == original


def test_bedrock_templates_render_after_request_preparation() -> None:
    from instructor.v2.core.registry import mode_registry

    kwargs = {
        "model": "example-model",
        "messages": [
            {"role": "system", "content": "Classify {{ topic }}"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Report: {{ text }}"},
                    {"cachePoint": {"type": "default"}},
                ],
            },
        ],
    }
    original = deepcopy(kwargs)
    handlers = mode_registry.get_handlers(Provider.BEDROCK, Mode.TOOLS)
    _, prepared = handlers.request_handler(response_model=None, kwargs=kwargs)
    result = handle_templating(
        prepared, Mode.BEDROCK_TOOLS, context={"topic": "airports", "text": "snow"}
    )

    assert result["system"] == [{"text": "Classify airports"}]
    assert result["messages"][0]["content"] == [
        {"text": "Report: snow"},
        {"cachePoint": {"type": "default"}},
    ]
    assert kwargs == original


@pytest.mark.parametrize("provider", [Provider.ANTHROPIC, Provider.BEDROCK])
@pytest.mark.parametrize(
    ("system", "expected"),
    [
        ("You help {{ name }}.", "You help Ada."),
        (
            [{"type": "text", "text": "You help {{ name }}."}],
            [{"type": "text", "text": "You help Ada."}],
        ),
    ],
    ids=["string", "list"],
)
def test_top_level_system_renders_as_string_or_blocks(
    provider: Provider, system: Any, expected: Any
) -> None:
    kwargs = {"system": system, "messages": [{"role": "user", "content": "Hi"}]}
    original = deepcopy(kwargs)

    result = handle_templating(kwargs, Mode.TOOLS, provider, {"name": "Ada"})

    assert result["system"] == expected
    assert kwargs == original


@pytest.mark.parametrize("mode", [Mode.TOOLS, Mode.JSON])
def test_genai_templates_render_after_request_preparation(mode: Mode) -> None:
    pytest.importorskip("google.genai.types")
    from pydantic import BaseModel

    import instructor.v2.providers.genai.handlers  # noqa: F401
    from instructor.v2.core.registry import mode_registry

    class Report(BaseModel):
        summary: str

    kwargs = {
        "model": "gemini-2.5-flash",
        "messages": [
            {"role": "system", "content": "Classify {{ topic }}"},
            {"role": "user", "content": "Report: {{ text }}"},
        ],
    }
    original = deepcopy(kwargs)
    handlers = mode_registry.get_handlers(Provider.GENAI, mode)
    _, prepared = handlers.request_handler(response_model=Report, kwargs=kwargs)
    prepared_system_before = prepared["config"].system_instruction

    result = handle_templating(
        prepared,
        mode,
        provider=Provider.GENAI,
        context={"topic": "airports", "text": "snow"},
    )

    assert result["config"].system_instruction == "Classify airports\n"
    assert result["contents"][0].parts[0].text == "Report: snow"
    assert prepared["config"].system_instruction == prepared_system_before
    assert kwargs == original


def test_genai_system_instruction_renders_all_content_shapes() -> None:
    types = pytest.importorskip("google.genai.types")

    # String system_instruction without contents
    str_config = types.GenerateContentConfig(system_instruction="You help {{ name }}.")
    str_result = handle_templating(
        {"config": str_config},
        Mode.TOOLS,
        provider=Provider.GENAI,
        context={"name": "Ada"},
    )
    assert str_result["config"].system_instruction == "You help Ada."
    assert str_config.system_instruction == "You help {{ name }}."

    # Content system_instruction
    content_config = types.GenerateContentConfig(
        system_instruction=types.Content(
            parts=[types.Part.from_text(text="You help {{ name }}.")]
        )
    )
    content_result = handle_templating(
        {"config": content_config},
        Mode.GENAI_TOOLS,
        context={"name": "Ada"},
    )
    assert content_result["config"].system_instruction.parts[0].text == "You help Ada."
    assert content_config.system_instruction.parts[0].text == "You help {{ name }}."

    # Part system_instruction
    part_config = types.GenerateContentConfig(
        system_instruction=types.Part.from_text(text="You help {{ name }}.")
    )
    part_result = handle_templating(
        {"config": part_config},
        Mode.GENAI_TOOLS,
        context={"name": "Ada"},
    )
    assert part_result["config"].system_instruction.text == "You help Ada."
    assert part_config.system_instruction.text == "You help {{ name }}."

    # List system_instruction (including non-text Part left untouched)
    binary_part = types.Part.from_bytes(
        data=b"abc", mime_type="application/octet-stream"
    )
    list_config = types.GenerateContentConfig(
        system_instruction=[
            "Hello {{ name }}",
            types.Part.from_text(text="Role: {{ role }}"),
            binary_part,
        ]
    )
    list_result = handle_templating(
        {"config": list_config},
        Mode.GENAI_TOOLS,
        context={"name": "Ada", "role": "analyst"},
    )
    assert list_result["config"].system_instruction[0] == "Hello Ada"
    assert list_result["config"].system_instruction[1].text == "Role: analyst"
    assert list_result["config"].system_instruction[2] is binary_part
    assert list_config.system_instruction[0] == "Hello {{ name }}"
    assert list_config.system_instruction[1].text == "Role: {{ role }}"

    # Dict config
    dict_kwargs: dict[str, Any] = {
        "config": {"system_instruction": "You help {{ name }}."}
    }
    dict_original = deepcopy(dict_kwargs)
    dict_result = handle_templating(
        dict_kwargs,
        Mode.GENAI_TOOLS,
        context={"name": "Ada"},
    )
    assert dict_result["config"]["system_instruction"] == "You help Ada."
    assert dict_kwargs == dict_original


@pytest.mark.parametrize("provider", [Provider.OPENAI, Provider.AZURE_OPENAI])
@pytest.mark.parametrize(
    "mode", [Mode.RESPONSES_TOOLS, Mode.RESPONSES_TOOLS_WITH_INBUILT_TOOLS]
)
def test_responses_instructions_render_with_templating(
    provider: Provider, mode: Mode
) -> None:
    kwargs = {
        "instructions": "Classify {{ topic }}.",
        "messages": [{"role": "user", "content": "Report: {{ text }}"}],
    }
    original = deepcopy(kwargs)

    result = handle_templating(
        kwargs,
        mode,
        provider=provider,
        context={"topic": "airports", "text": "snow"},
    )

    assert result["instructions"] == "Classify airports."
    assert result["messages"][0]["content"] == "Report: snow"
    assert kwargs == original


def test_responses_instructions_render_without_messages() -> None:
    kwargs = {"instructions": "You help {{ name }}."}
    result = handle_templating(
        kwargs,
        Mode.RESPONSES_TOOLS,
        provider=Provider.OPENAI,
        context={"name": "Ada"},
    )
    assert result["instructions"] == "You help Ada."


def test_non_responses_mode_leaves_instructions_untouched() -> None:
    kwargs = {
        "instructions": "Keep {{ untouched }}",
        "messages": [{"role": "user", "content": "Hello {{ name }}"}],
    }
    result = handle_templating(
        kwargs,
        Mode.TOOLS,
        provider=Provider.OPENAI,
        context={"name": "Ada"},
    )
    assert result["instructions"] == "Keep {{ untouched }}"
    assert result["messages"][0]["content"] == "Hello Ada"
