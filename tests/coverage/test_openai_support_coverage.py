from __future__ import annotations

import json
from copy import deepcopy
from typing import Any, cast

import openai
import pytest
from hypothesis import given, settings, strategies as st
from openai.types.responses import Response
from pydantic import BaseModel, Field

from instructor.v2.core.client import AsyncInstructor, Instructor
from instructor.v2.core.errors import ClientError, ModeError
from instructor.v2.core.mode import Mode
from instructor.v2.core.multimodal import PDF, Audio, Image
from instructor.v2.core.providers import Provider
from instructor.v2.core.remote import RemoteContent
from instructor.v2.providers.openai import multimodal as openai_multimodal
from instructor.v2.providers.openai.client import (
    async_map_chat_completion_to_response,
    from_openai,
    map_chat_completion_to_response,
)
from instructor.v2.providers.openai.multimodal import audio_to_openai, image_to_openai, pdf_to_openai
from instructor.v2.providers.openai.schema import generate_openai_schema
from instructor.v2.providers.openrouter.client import from_openrouter
from instructor.v2.providers.perplexity.client import from_perplexity
from tests import openai_http as httpx
from tests.coverage._streams import resolve
from tests.v2._modes import mode_warning


def _response_payload(model: str) -> dict[str, Any]:
    return {
        "id": "resp_coverage",
        "object": "response",
        "created_at": 1,
        "model": model,
        "output": [],
        "parallel_tool_calls": False,
        "tool_choice": "auto",
        "tools": [],
    }


async def test_response_mapping_uses_real_sdk_types(asynchronous):
    seen: list[dict[str, Any]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/responses")
        body = json.loads(request.content)
        seen.append(body)
        return httpx.Response(200, json=_response_payload(body["model"]))

    lane = "async" if asynchronous else "sync"
    messages = [{"role": "user", "content": f"Hello from {lane}"}]
    options = {"model": f"gpt-test-{lane}", "metadata": {"lane": lane}}
    create = async_map_chat_completion_to_response if asynchronous else map_chat_completion_to_response
    async with httpx.connected("https://openai.invalid/v1", asynchronous, handle) as sdk:
        response = await resolve(create(messages, sdk, **options), asynchronous)
        assert isinstance(response, Response) and response.id == "resp_coverage"
        assert response.model == options["model"] and seen == [{"input": messages, **options}]


async def test_unregistered_mode_is_rejected(asynchronous):
    async with httpx.connected("https://openai.invalid/v1", asynchronous) as sdk:
        with pytest.raises(ModeError) as error:
            from_openai(sdk, mode=Mode.GEMINI_TOOLS)
        assert error.value.mode == Mode.GEMINI_TOOLS.value and error.value.provider == Provider.OPENAI.value
        assert Mode.TOOLS.value in error.value.valid_modes


@given(st.one_of(st.just(object()), st.none(), st.integers(), st.text(), st.lists(st.integers())))
def test_openai_factory_rejects_an_invalid_client(invalid):
    """1fffc127, 712f3bb9. Unsupported clients get a diagnostic. The current API raises ClientError."""
    with pytest.raises(ClientError, match=f"Got: {type(invalid).__name__}") as error:
        from_openai(cast(openai.OpenAI, invalid), mode=Mode.TOOLS)

    assert "OpenAI, AsyncOpenAI" in str(error.value)


@pytest.mark.parametrize(
    "create,provider,options,mode",
    [
        (from_openrouter, Provider.OPENROUTER, {"mode": Mode.JSON_SCHEMA, "model": "router-model"}, Mode.JSON_SCHEMA),
        (from_perplexity, Provider.PERPLEXITY, {"model": "perplexity-model"}, Mode.MD_JSON),
        (from_openai, Provider.OPENAI, {"mode": Mode.RESPONSES_TOOLS_WITH_INBUILT_TOOLS}, Mode.RESPONSES_TOOLS),
    ],
)
async def test_wrappers_keep_provider_and_client_and_normalize_mode(asynchronous, create, provider, options, mode):
    async with httpx.connected(f"https://{provider.value}.invalid/v1", asynchronous) as sdk:
        with mode_warning(options.get("mode", mode)):
            wrapped = create(sdk, **options)
        assert type(wrapped) is (AsyncInstructor if asynchronous else Instructor)
        assert wrapped.client is sdk and wrapped.provider is provider and wrapped.mode is mode


def test_openai_multimodal_encoders_cover_response_and_error_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    for url in ("https://cdn.example.invalid/image.png", "data:image/png;base64,aW1hZ2U="):
        image = Image(source=url, media_type="image/png")
        assert image_to_openai(image, Mode.RESPONSES_TOOLS) == {"type": "input_image", "image_url": url}
        assert image_to_openai(image, Mode.TOOLS) == {"type": "image_url", "image_url": {"url": url}}

    with pytest.raises(ValueError, match="Image data is missing"):
        image_to_openai(Image(source="missing-image", media_type="image/png"), Mode.TOOLS)

    audio = Audio(source="clip.wav", media_type="audio/wav", data="YXVkaW8=")
    assert audio_to_openai(audio, Mode.TOOLS) == {
        "type": "input_audio",
        "input_audio": {"data": "YXVkaW8=", "format": "wav"},
    }
    with pytest.raises(ValueError, match="Responses doesn't support audio"):
        audio_to_openai(audio, Mode.RESPONSES_TOOLS_WITH_INBUILT_TOOLS)

    requested: list[tuple[str, int]] = []

    def fetch(url: str, *, max_bytes: int, timeout: int) -> RemoteContent:
        requested.append((url, timeout))
        assert max_bytes > 0
        return RemoteContent(content=b"%PDF-1.7\ncoverage", content_type="application/pdf", url=url)

    monkeypatch.setattr(openai_multimodal, "fetch_remote_content", fetch)
    url = "https://cdn.example.invalid/report.pdf"
    uri = "data:application/pdf;base64,cGRm"
    for source, encoded in [(url, "data:application/pdf;base64,JVBERi0xLjcKY292ZXJhZ2U="), (uri, uri)]:
        pdf = PDF(source=source)
        file = {"filename": source, "file_data": encoded}
        assert pdf_to_openai(pdf, Mode.RESPONSES_TOOLS) == {"type": "input_file", **file}
        assert pdf_to_openai(pdf, Mode.TOOLS) == {"type": "file", "file": file}
    assert requested == [(url, 30)] * 2

    with pytest.raises(ValueError, match="PDF data is missing"):
        pdf_to_openai(PDF(source="missing-pdf"), Mode.TOOLS)


@given(st.text(alphabet="ABC雪", min_size=1, max_size=20), st.booleans())
@settings(max_examples=20)
def test_provider_tools_share_metadata_without_editing_the_model_schema(name, native):
    from instructor.v2.providers.anthropic.schema import tool_schema
    from instructor.v2.providers.openai.schema import function_tool

    class Contact(BaseModel):
        """A contact extracted from a note.

        Args:
            name: The contact's full name.
            nickname: A short display name.
            unknown: This parameter is intentionally not a model field.
        """

        name: str
        nickname: str = Field(description="Keep the explicit field description.")
        visits: int = 0

    original = Contact.model_json_schema()
    original["title"] = name
    if not native:
        original.pop("description")
    shared = deepcopy(original)
    calls = []

    def render(cls):
        calls.append(cls)
        return shared

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Contact, "model_json_schema", classmethod(render))
        anthropic = tool_schema(Contact)
        schema = function_tool(Contact)["function"]
    assert calls == [Contact, Contact]
    assert shared == anthropic["input_schema"] == original
    assert schema["name"] == anthropic["name"] == name
    assert (
        schema["description"]
        == anthropic["description"]
        == original.get("description", "A contact extracted from a note.")
    )
    properties = schema["parameters"]["properties"]
    assert properties["name"]["description"] == "The contact's full name."
    assert properties["nickname"]["description"] == "Keep the explicit field description."
    assert "unknown" not in properties
    assert schema["parameters"]["required"] == ["name", "nickname"]


def test_openai_schema_supplies_a_description_when_the_model_has_no_help_text() -> None:
    class Count(BaseModel):
        value: int

    Count.__doc__ = None
    schema = generate_openai_schema(Count)

    assert schema["description"] == ("Correctly extracted `Count` with all the required parameters with correct types")
    assert schema["parameters"]["required"] == ["value"]
