from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from instructor import Mode
from instructor.v2.providers.genai.handlers import (
    GenAIToolsHandler,
    GenAIStructuredOutputsHandler,
    reask_genai_structured_outputs,
    reask_genai_tools,
)
from tests.v2._fake_genai import FakeContent, FakePart, install_fake_genai


class FakeGenerateContentConfig:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


def _install_fake_genai_types(monkeypatch: pytest.MonkeyPatch) -> None:
    install_fake_genai(
        monkeypatch,
        extra_types={
            "GenerateContentConfig": FakeGenerateContentConfig,
        },
    )


def test_reask_genai_tools_without_function_call_appends_user_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_genai_types(monkeypatch)
    existing_content = FakeContent(role="model", parts=[FakePart(text="hi")])
    response = SimpleNamespace(candidates=[SimpleNamespace(content=existing_content)])

    result = reask_genai_tools({"contents": []}, response, ValueError("bad schema"))

    assert result["contents"][0] is existing_content
    assert result["contents"][1].role == "user"
    assert "Validation Error found" in result["contents"][1].parts[0].text


def test_reask_genai_tools_with_function_call_appends_user_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_genai_types(monkeypatch)
    function_call = SimpleNamespace(name="Answer")
    content = FakeContent(role="model", parts=[FakePart(function_call=function_call)])
    response = SimpleNamespace(candidates=[SimpleNamespace(content=content)])

    result = reask_genai_tools({"contents": []}, response, ValueError("bad schema"))

    assert result["contents"][0] is content
    assert result["contents"][1].role == "user"
    assert result["contents"][1].role != "tool"
    function_response = result["contents"][1].parts[0].function_response
    assert function_response["name"] == "Answer"
    assert "Validation Error found" in function_response["response"]["error"]


@pytest.mark.parametrize(
    "response_kind",
    ["content", "none", "empty", "no_content", "no_parts", "empty_parts"],
)
def test_reask_genai_structured_outputs_appends_user_error(
    response_kind: str,
) -> None:
    types = pytest.importorskip("google.genai.types")
    original_content = types.UserContent(parts=[types.Part.from_text(text="hello")])
    kwargs = {"contents": [original_content]}
    model_content = types.ModelContent(
        parts=[types.Part(text='{"bad": true}', thought_signature=b"signature")]
    )
    response = {
        "content": types.GenerateContentResponse(
            candidates=[types.Candidate(content=model_content)]
        ),
        "none": None,
        "empty": types.GenerateContentResponse(candidates=[]),
        "no_content": types.GenerateContentResponse(candidates=[types.Candidate()]),
        "no_parts": types.GenerateContentResponse(
            candidates=[types.Candidate(content=types.Content(role="model"))]
        ),
        "empty_parts": types.GenerateContentResponse(
            candidates=[types.Candidate(content=types.Content(role="model", parts=[]))]
        ),
    }[response_kind]

    result = reask_genai_structured_outputs(kwargs, response, ValueError("bad json"))

    assert result["contents"][-1].role == "user"
    assert "bad json" in result["contents"][-1].parts[0].text
    assert result is not kwargs
    assert kwargs["contents"] == [original_content]
    assert result["contents"] is not kwargs["contents"]
    assert result["contents"][0] is original_content
    if response_kind == "content":
        assert [content.role for content in result["contents"]] == [
            "user",
            "model",
            "user",
        ]
        assert result["contents"][-2] is model_content
        assert result["contents"][-2].parts[0].thought_signature == b"signature"
    else:
        assert len(result["contents"]) == 2

    retried = GenAIStructuredOutputsHandler(mode=Mode.JSON).handle_reask(
        result, response, ValueError("still invalid")
    )
    assert retried["contents"] is not result["contents"]
    assert retried["contents"][-1].role == "user"
    assert "bad json" in result["contents"][-1].parts[0].text
    assert "still invalid" in retried["contents"][-1].parts[0].text


def test_tools_handler_prepare_request_without_response_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_genai_types(monkeypatch)
    monkeypatch.setattr(
        "instructor.v2.providers.gemini.utils.convert_to_genai_messages",
        lambda messages: ["converted", *messages],
    )
    monkeypatch.setattr(
        "instructor.v2.providers.genai.handlers.extract_genai_multimodal_content",
        lambda contents, autodetect_images: [*contents, autodetect_images],
    )

    handler = GenAIToolsHandler(mode=Mode.TOOLS)
    model, kwargs = handler.prepare_request(
        None,
        {
            "messages": [{"role": "user", "content": "hello"}],
            "system": "system note",
            "autodetect_images": True,
            "temperature": 0.2,
        },
    )

    assert model is None
    assert kwargs["contents"] == [
        "converted",
        {"role": "user", "content": "hello"},
        True,
    ]
    assert kwargs["config"].kwargs["system_instruction"] == "system note"
    assert "temperature" not in kwargs


def _system_instruction_text(config: Any) -> str:
    instruction = getattr(config, "system_instruction", None)
    if instruction is None:
        stored = getattr(config, "kwargs", None)
        if isinstance(stored, dict):
            instruction = stored.get("system_instruction")
    if instruction is None:
        return ""
    if isinstance(instruction, str):
        return instruction
    parts = getattr(instruction, "parts", None) or []
    texts = [getattr(part, "text", None) or "" for part in parts]
    if any(texts):
        return "".join(texts)
    return str(instruction)


_TRAVEL_SYSTEM = "You are a travel assistant. Answer briefly, in English."
_GERMAN_SYSTEM = "From now on, reply only in German."
_TRAVEL_HISTORY = [
    {"role": "user", "content": "Is the Paris-Lyon train running today?"},
    {"role": "model", "content": "Yes, all lines are running."},
    {"role": "system", "content": _GERMAN_SYSTEM},
    {"role": "user", "content": "Any delays expected later today?"},
]


@pytest.mark.parametrize("mode", [Mode.TOOLS, Mode.JSON])
def test_prepare_request_merges_system_kwarg_with_history_system_messages(
    monkeypatch: pytest.MonkeyPatch,
    mode: Mode,
) -> None:
    _install_fake_genai_types(monkeypatch)
    handler_cls = (
        GenAIToolsHandler if mode == Mode.TOOLS else GenAIStructuredOutputsHandler
    )

    _, request = handler_cls(mode=mode).prepare_request(
        None,
        {"system": _TRAVEL_SYSTEM, "messages": list(_TRAVEL_HISTORY)},
    )

    instruction = _system_instruction_text(request["config"])
    assert _TRAVEL_SYSTEM in instruction
    assert _GERMAN_SYSTEM in instruction
    assert instruction.index(_TRAVEL_SYSTEM) < instruction.index(_GERMAN_SYSTEM)
    assert instruction == f"{_TRAVEL_SYSTEM}\n\n{_GERMAN_SYSTEM}\n\n"
    assert [content.role for content in request["contents"]] == [
        "user",
        "model",
        "user",
    ]
    assert [content.parts[0].text for content in request["contents"]] == [
        "Is the Paris-Lyon train running today?",
        "Yes, all lines are running.",
        "Any delays expected later today?",
    ]


class _Reply(BaseModel):
    text: str


@pytest.mark.parametrize("mode", [Mode.TOOLS, Mode.JSON])
def test_prepare_request_with_response_model_merges_system_kwarg_and_history(
    mode: Mode,
) -> None:
    pytest.importorskip("google.genai.types")
    handler_cls = (
        GenAIToolsHandler if mode == Mode.TOOLS else GenAIStructuredOutputsHandler
    )

    _, request = handler_cls(mode=mode).prepare_request(
        _Reply,
        {"system": _TRAVEL_SYSTEM, "messages": list(_TRAVEL_HISTORY)},
    )

    instruction = _system_instruction_text(request["config"])
    assert _TRAVEL_SYSTEM in instruction
    assert _GERMAN_SYSTEM in instruction
    assert instruction.index(_TRAVEL_SYSTEM) < instruction.index(_GERMAN_SYSTEM)
    assert instruction.startswith(_TRAVEL_SYSTEM)
    assert [content.parts[0].text for content in request["contents"]] == [
        "Is the Paris-Lyon train running today?",
        "Yes, all lines are running.",
        "Any delays expected later today?",
    ]


@pytest.mark.parametrize("mode", [Mode.TOOLS, Mode.JSON])
@pytest.mark.parametrize("response_model", [None, _Reply])
@pytest.mark.parametrize("system_kind", ["content", "content_dict", "part", "list"])
def test_prepare_request_preserves_native_system_instruction_parts(
    mode: Mode, response_model: type[BaseModel] | None, system_kind: str
) -> None:
    types = pytest.importorskip("google.genai.types")
    first = types.Part.from_text(text="First policy")
    second = types.Part.from_text(text="Second policy")
    original = types.Content(role="user", parts=[first, second])
    options = {
        "content": original,
        "content_dict": original.model_dump(exclude_none=True),
        "part": first,
        "list": ["First policy", second],
    }
    handler_cls = (
        GenAIToolsHandler if mode == Mode.TOOLS else GenAIStructuredOutputsHandler
    )

    _, request = handler_cls(mode=mode).prepare_request(
        response_model,
        {"system": options[system_kind], "messages": list(_TRAVEL_HISTORY)},
    )

    config = request["config"]
    instruction = (
        config["system_instruction"]
        if isinstance(config, dict)
        else config.system_instruction
    )
    parts = instruction.parts if isinstance(instruction, types.Content) else instruction
    texts = [part if isinstance(part, str) else part.text for part in parts]
    expected = ["First policy"]
    if system_kind != "part":
        expected.append("Second policy")
    assert texts[:-1] == expected
    assert texts[-1].strip() == _GERMAN_SYSTEM
    assert [part.text for part in original.parts] == ["First policy", "Second policy"]
    assert options["list"] == ["First policy", second]


def test_structured_outputs_parse_response_unwraps_adapter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    handler = GenAIStructuredOutputsHandler(mode=Mode.JSON)

    class FakeAdapterBase:
        pass

    class FakeAdapter(FakeAdapterBase):
        def __init__(self, content: str) -> None:
            self.content = content

    monkeypatch.setattr(
        "instructor.v2.providers.genai.handlers.AdapterBase",
        FakeAdapterBase,
    )
    monkeypatch.setattr(
        "instructor.v2.providers.genai.handlers.parse_genai_structured_outputs",
        lambda *_args, **_kwargs: FakeAdapter("done"),
    )

    class FakeResponseModel(BaseModel):
        pass

    result = handler.parse_response(
        response=SimpleNamespace(),
        response_model=FakeResponseModel,
        stream=False,
    )

    assert result == "done"


def _raw_request_case(name: str, types: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (extra request kwargs, expected config fields) for a raw request."""
    harassment = types.HarmCategory.HARM_CATEGORY_HARASSMENT
    only_high = types.HarmBlockThreshold.BLOCK_ONLY_HIGH
    safety = [types.SafetySetting(category=harassment, threshold=only_high)]
    return {
        "openai_options": (
            {
                "max_tokens": 16,
                "temperature": 0,
                "top_p": 0.5,
                "n": 1,
                "stop": ["END"],
                "seed": 3,
                "presence_penalty": 0.1,
                "frequency_penalty": 0.2,
            },
            {
                "max_output_tokens": 16,
                "temperature": 0,
                "top_p": 0.5,
                "candidate_count": 1,
                "stop_sequences": ["END"],
                "seed": 3,
                "presence_penalty": 0.1,
                "frequency_penalty": 0.2,
                # No default safety settings or schema on the raw path.
                "safety_settings": None,
                "tools": None,
                "response_schema": None,
            },
        ),
        # Top-level options beat generation_config; explicit config beats both.
        "precedence": (
            {
                "generation_config": {"max_tokens": 8, "temperature": 0.3},
                "temperature": 0.9,
                "config": types.GenerateContentConfig(max_output_tokens=32),
            },
            {"max_output_tokens": 32, "temperature": 0.9},
        ),
        "thinking_and_safety_list": (
            {
                "thinking_config": types.ThinkingConfig(thinking_budget=0),
                "safety_settings": safety,
            },
            {
                "thinking_config": types.ThinkingConfig(thinking_budget=0),
                "safety_settings": safety,
            },
        ),
        "safety_mapping": (
            {"safety_settings": {harassment: only_high}},
            {"safety_settings": safety},
        ),
    }[name]


@pytest.mark.parametrize(
    "case",
    ["openai_options", "precedence", "thinking_and_safety_list", "safety_mapping"],
)
@pytest.mark.parametrize("mode", [Mode.TOOLS, Mode.JSON])
def test_raw_request_keeps_generation_options(mode: Mode, case: str) -> None:
    types = pytest.importorskip("google.genai.types")
    handler_cls = (
        GenAIToolsHandler if mode == Mode.TOOLS else GenAIStructuredOutputsHandler
    )
    extra, expected = _raw_request_case(case, types)

    _, request = handler_cls(mode=mode).prepare_request(
        None, {"messages": [{"role": "user", "content": "Say hello"}], **extra}
    )

    config = request["config"]
    assert isinstance(config, types.GenerateContentConfig)
    assert {key: getattr(config, key) for key in expected} == expected
    assert not (set(extra) - {"config"}) & set(request)
