from __future__ import annotations

import sys

import pytest

from instructor.v2.core.errors import ConfigurationError
from instructor.v2.core.multimodal import Image
from instructor.v2.providers.gemini import utils
from tests._models import Answer


def test_genai_keeps_native_turns_and_files_by_identity():
    types = pytest.importorskip("google.genai.types")
    existing = types.UserContent(parts=[types.Part(text="existing")])
    uploaded = types.File(name="files/local")
    image = Image(source="gs://bucket/file", media_type="image/png", data="QQ==")
    first, turn, file, mixed = utils.convert_to_genai_messages(
        ["hello", existing, uploaded, {"role": "user", "content": ["one", image]}]
    )
    assert first == types.Content(role="user", parts=[types.Part(text="hello")])
    assert turn is existing and file is uploaded
    data = types.Part.from_bytes(data=b"A", mime_type="image/png")
    assert mixed == types.Content(role="user", parts=[types.Part(text="one"), data])


def test_vertexai_wrappers_preserve_tools_and_generation_config(monkeypatch):
    from instructor.v2.providers.vertexai import handlers, parallel

    monkeypatch.setattr(handlers, "vertexai_process_response", lambda *_: (["prompt"], ["tools"], "ANY"))
    monkeypatch.setattr(handlers, "vertexai_process_json_response", lambda *_: (["prompt"], "json"))
    monkeypatch.setattr(parallel, "VertexAIParallelModel", lambda typehint: ("parallel", typehint))
    tool_args = {"contents": ["prompt"], "tools": ["tools"], "tool_config": "ANY"}
    assert utils.handle_vertexai_tools(Answer, {}) == (Answer, tool_args)
    assert utils.handle_vertexai_parallel_tools(tuple[Answer], {}) == (("parallel", tuple[Answer]), tool_args)
    assert utils.handle_vertexai_json(Answer, {}) == (Answer, {"contents": ["prompt"], "generation_config": "json"})
    with pytest.raises(ConfigurationError, match="stream=True is not supported"):
        utils.handle_vertexai_parallel_tools(tuple[Answer], {"stream": True})


def test_map_to_gemini_function_schema_raises_helpful_error_when_jsonref_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "jsonref", None)

    with pytest.raises(ConfigurationError, match="instructor\\[google-genai\\]"):
        utils.map_to_gemini_function_schema(Answer.model_json_schema())


@pytest.mark.parametrize("limit", ["BLOCK_ONLY_HIGH", 2, 3])
def test_safety_uses_severity_and_never_changes_user_settings(monkeypatch, limit):
    monkeypatch.setattr(utils, "_default_safety_thresholds", lambda: {"hate": limit, "harassment": 1})
    for current in [0, 1, 2, 3, 4, "BLOCK_LOW_AND_ABOVE", "BLOCK_MEDIUM_AND_ABOVE", "BLOCK_NONE", "OFF", None]:
        weak = current in (4, "BLOCK_NONE", "OFF", None) or (current == 3 and limit == 2)
        request = {"safety_settings": {"hate": current}, "generation_config": {"max_tokens": 32}}
        result = utils.update_gemini_kwargs(request)
        assert result["safety_settings"] == {"hate": limit if weak else current, "harassment": 1}
        assert result["generation_config"] == {"max_output_tokens": 32}
        assert request == {"safety_settings": {"hate": current}, "generation_config": {"max_tokens": 32}}
    native = [{"category": "hate", "threshold": "BLOCK_LOW_AND_ABOVE"}]
    assert utils.update_gemini_kwargs({"safety_settings": native})["safety_settings"] == native
