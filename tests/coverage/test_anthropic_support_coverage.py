"""Behavior tests for the small Anthropic v2 support modules."""

from __future__ import annotations

import base64
from collections.abc import Iterable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Union, cast
from unittest.mock import Mock, patch

import anthropic
import pytest
from hypothesis import given, settings, strategies as st
from pydantic import BaseModel, ValidationInfo, field_validator

from instructor.v2.core.client import AsyncInstructor, Instructor
from instructor.v2.core.errors import ClientError, ModeError, ResponseParsingError
from instructor.v2.core.mode import Mode, reset_deprecated_mode_warnings
from instructor.v2.core.multimodal import PDF, Audio, Image, ImageWithCacheControl
from instructor.v2.core.providers import Provider
from instructor.v2.providers.anthropic import client as anthropic_client, multimodal, templating
from instructor.v2.providers.anthropic.parallel import AnthropicParallelModel, handle_parallel_model
from tests.coverage._anthropic import sdk_httpx, tool
from tests.coverage._streams import resolve


def test_anthropic_factory_validates_mode_and_client() -> None:
    client = anthropic.Anthropic(
        api_key="test-key", base_url="https://anthropic.invalid", http_client=sdk_httpx.Client(trust_env=False)
    )

    with pytest.raises(ModeError) as error:
        anthropic_client.from_anthropic(client, mode=Mode.TOOLS_STRICT)
    assert error.value.mode == Mode.TOOLS_STRICT.value
    assert error.value.provider == Provider.ANTHROPIC.value
    assert Mode.TOOLS.value in error.value.valid_modes

    with pytest.raises(ClientError, match="Got: object") as error:
        anthropic_client.from_anthropic(cast(anthropic.Anthropic, object()), mode=Mode.TOOLS)
    assert "Anthropic" in str(error.value)
    assert "AsyncAnthropicVertex" in str(error.value)
    client.close()


@pytest.mark.parametrize("source", [None, object(), "x" * 5000])
def test_unusable_local_pdf_sources_return_none(source: Any) -> None:
    assert multimodal._read_local_pdf(source) is None


@settings(max_examples=10)
@given(beta=st.booleans(), limit=st.integers(1, 4096))
async def test_anthropic_factory_binds_the_requested_endpoint(asynchronous, beta, limit):
    """d15209a4, 503904a3. Beta selects the right endpoint and preserves the SDK's async contract."""

    reset_deprecated_mode_warnings()
    cls = anthropic.AsyncAnthropic if asynchronous else anthropic.Anthropic
    http = sdk_httpx.AsyncClient if asynchronous else sdk_httpx.Client
    sdk = cls(api_key="unit", base_url="https://anthropic.invalid", http_client=http(trust_env=False))
    select = Mock(side_effect=lambda **kw: kw["func"])
    try:
        with (
            patch.object(anthropic_client, "patch_v2", select),
            pytest.warns(DeprecationWarning, match="ANTHROPIC_JSON is deprecated"),
        ):
            wrapped = anthropic_client.from_anthropic(
                sdk, mode=Mode.ANTHROPIC_JSON, beta=beta, model="claude", temperature=0, max_tokens=limit
            )
        target = (sdk.beta if beta else sdk).messages.create
        assert type(wrapped) is (AsyncInstructor if asynchronous else Instructor)
        assert wrapped.mode is Mode.JSON and wrapped.provider is Provider.ANTHROPIC
        assert wrapped.create_fn == target and wrapped.kwargs == {"temperature": 0, "max_tokens": limit}
        select.assert_called_once_with(func=target, provider=Provider.ANTHROPIC, mode=Mode.JSON, default_model="claude")
    finally:
        await resolve(sdk.close(), asynchronous)


def test_anthropic_multimodal_encodes_remote_image(monkeypatch: pytest.MonkeyPatch) -> None:
    image_calls: list[str] = []
    url = "https://example.test/diagram.png"

    def fetch(source: str) -> str:
        image_calls.append(source)
        return "aW1hZ2U="

    monkeypatch.setattr(Image, "url_to_base64", staticmethod(fetch))
    image = Image.from_url(url)
    for _ in range(2):
        assert image.to_anthropic() == {
            "type": "image",
            "source": {"type": "base64", "media_type": "image/png", "data": "aW1hZ2U="},
        }
    assert image_calls == [url]
    assert image.data == "aW1hZ2U="


def test_anthropic_pdf_reads_local_path_without_network(tmp_path: Path) -> None:
    """Local PDF sources are read from disk, not fetched over HTTP.

    ``PDF`` accepts a filesystem path as its source, and ``data`` is only
    pre-populated by the ``from_path``/``autodetect`` constructors. A ``PDF``
    built directly from a path therefore reaches the encoder with no data and
    must be read from disk.
    """
    pdf_bytes = b"%PDF-1.7\nlocal\n%%EOF\n"
    pdf_path = tmp_path / "local.pdf"
    pdf_path.write_bytes(pdf_bytes)

    pdf = PDF(source=pdf_path, media_type="application/pdf")
    assert pdf.data is None

    assert multimodal.pdf_to_anthropic(pdf) == {
        "type": "document",
        "source": {"type": "base64", "media_type": "application/pdf", "data": base64.b64encode(pdf_bytes).decode()},
    }

    assert pdf.data == base64.b64encode(pdf_bytes).decode()


def test_anthropic_pdf_without_data_raises_clear_error(tmp_path: Path) -> None:
    """A source that is neither data, a URL, nor a readable file errors clearly."""
    missing = PDF(source=tmp_path / "does-not-exist.pdf", media_type="application/pdf", data=None)
    with pytest.raises(ValueError, match="PDF data is missing"):
        multimodal.pdf_to_anthropic(missing)


def test_anthropic_multimodal_handles_pdf_urls_cache_control_and_audio() -> None:
    remote_pdf = PDF(source="https://example.test/handbook.pdf", media_type="application/pdf", data=None)
    assert multimodal.pdf_to_anthropic(remote_pdf) == {
        "type": "document",
        "source": {"type": "url", "url": "https://example.test/handbook.pdf"},
    }

    image = ImageWithCacheControl(
        source="data:image/png;base64,aW1hZ2U=",
        media_type="image/png",
        data="aW1hZ2U=",
        cache_control={"type": "ephemeral", "ttl": "5m"},
    )
    assert multimodal.image_with_cache_control_to_anthropic(image) == {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": "aW1hZ2U="},
        "cache_control": {"type": "ephemeral", "ttl": "5m"},
    }
    image.cache_control = None
    assert "cache_control" not in multimodal.image_with_cache_control_to_anthropic(image)

    cached_pdf = PDF(source="data:application/pdf;base64,cGRm", media_type="application/pdf", data="cGRm")
    assert multimodal.pdf_with_cache_control_to_anthropic(cached_pdf) == {
        "type": "document",
        "source": {"type": "base64", "media_type": "application/pdf", "data": "cGRm"},
        "cache_control": {"type": "ephemeral"},
    }
    with pytest.raises(NotImplementedError, match="Anthropic is not supported yet"):
        multimodal.audio_to_anthropic(Audio.from_base64("data:audio/wav;base64,YXVkaW8="))


class Contact(BaseModel):
    """A person mentioned in the message."""

    name: str
    score: int

    @field_validator("score", mode="after")
    @classmethod
    def add_context_bonus(cls, value: int, info: ValidationInfo) -> int:
        return value + info.context.get("bonus", 0) if info.context else value


class Reminder(BaseModel):
    """A reminder requested by the user."""

    text: str


def test_anthropic_parallel_schema_and_response_filtering() -> None:
    typehint = Iterable[Union[Contact, Reminder]]
    schemas = handle_parallel_model(typehint)

    assert [schema["name"] for schema in schemas] == ["Contact", "Reminder"]
    assert schemas[0]["description"] == "A person mentioned in the message."
    assert schemas[0]["input_schema"]["required"] == ["name", "score"]
    assert schemas[1]["input_schema"]["required"] == ["text"]

    parser = AnthropicParallelModel(typehint)
    blocks = [
        SimpleNamespace(text="ignored"),
        tool("Contact", {"name": "Ada", "score": 4}),
        tool("Reminder", {"text": "Send notes"}),
    ]
    valid = SimpleNamespace(content=blocks)
    response = SimpleNamespace(content=[*blocks, tool("Unknown", {})])
    assert list(parser.from_response(valid, Mode.PARALLEL_TOOLS, validation_context={"bonus": 3}, strict=True)) == [
        Contact(name="Ada", score=7),
        Reminder(text="Send notes"),
    ]
    with pytest.raises(ResponseParsingError, match="Unknown"):
        list(parser.from_response(response, Mode.PARALLEL_TOOLS, validation_context={"bonus": 3}, strict=True))
    with pytest.raises(ResponseParsingError, match="No tool calls"):
        parser.from_response(SimpleNamespace(content=blocks[:1]), Mode.PARALLEL_TOOLS)


def test_anthropic_template_preserves_non_text_blocks():
    opaque = [
        {"type": "image", "source": {"type": "url", "url": "image.invalid"}},
        {"type": "text", "text": 42},
        "plain text",
    ]
    message = {"role": "user", "content": [{"type": "text", "text": "Hello {{ name }}"}, *opaque]}
    render = Mock(return_value="Hello Ada")
    context = {"name": "Ada"}
    assert templating.process_message(message, context, render) is message
    assert message["content"] == [{"type": "text", "text": "Hello Ada"}, *opaque]
    assert templating.process_message({"role": "user"}, context, render) == {"role": "user"}
    render.assert_called_once_with("Hello {{ name }}", context)
