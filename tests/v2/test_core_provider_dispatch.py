"""Core adapters resolve provider helpers at call time, even when those helpers are replaced."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from instructor import Mode, Provider
from instructor.v2.core import retry, templating, usage
from instructor.v2.core.multimodal import (
    PDF,
    Audio,
    Image,
    ImageWithCacheControl,
    PDFWithCacheControl,
    PDFWithGenaiFile,
    extract_genai_multimodal_content,
)


def override(monkeypatch, target, **kwargs):
    mock = Mock(**kwargs)
    monkeypatch.setattr(f"instructor.v2.providers.{target}", mock)
    return mock


greeting = "Hello {{ name }}"


@pytest.mark.parametrize(
    "provider,message",
    [
        (Provider.OPENAI, {"content": greeting}),
        (Provider.ANTHROPIC, {"content": [{"type": "text", "text": greeting}]}),
        (Provider.GEMINI, {"parts": [greeting]}),
        (Provider.COHERE, {"message": greeting}),
    ],
)
def test_message_dispatch(monkeypatch, provider, message):
    fn = override(monkeypatch, f"{provider.value}.templating.process_message")
    context = {"name": "Ada"}
    assert templating.process_message(message, context, provider) is fn.return_value
    fn.assert_called_once_with(message, context, templating.apply_template)


def test_cohere_message_without_history():
    result = templating.handle_templating({"message": greeting}, Mode.TOOLS, Provider.COHERE, {"name": "Ada"})
    assert result == {"message": "Hello Ada", "chat_history": []}


def test_anthropic_usage_dispatch(monkeypatch):
    initialize = override(monkeypatch, "anthropic.usage.initialize_usage")
    update = override(monkeypatch, "anthropic.usage.update_total_usage", return_value=True)
    total = retry._initialize_usage(Mode.ANTHROPIC_TOOLS)
    assert total is initialize.return_value
    initialize.assert_called_once_with()
    response = SimpleNamespace(usage=object())
    assert usage.update_total_usage(response, total) is response
    update.assert_called_once_with(response.usage, total)


@pytest.mark.parametrize(
    "model,prefix,providers",
    [
        (Image, "image", ("openai", "anthropic", "genai")),
        (Audio, "audio", ("openai", "anthropic", "genai")),
        (PDF, "pdf", ("openai", "anthropic", "genai", "mistral")),
        (ImageWithCacheControl, "image_with_cache_control", ("anthropic",)),
        (PDFWithCacheControl, "pdf_with_cache_control", ("anthropic",)),
        (PDFWithGenaiFile, "uploaded_pdf", ("genai",)),
    ],
)
def test_media_encoder_dispatch(monkeypatch, model, prefix, providers):
    mime = "audio/wav" if model is Audio else "image/png" if issubclass(model, Image) else "application/pdf"
    media = model(source="local", media_type=mime, data="AA==")
    for provider in providers:
        method = f"to_{provider}"
        args = (Mode.TOOLS,) if provider == "openai" else ()
        encode = override(monkeypatch, f"{provider}.multimodal.{prefix}_{method}")
        assert getattr(media, method)(*args) is encode.return_value
        encode.assert_called_once_with(media, *args)


def test_genai_content_dispatch(monkeypatch):
    convert = override(monkeypatch, "genai.multimodal.extract_multimodal_content")
    contents = [object()]
    assert extract_genai_multimodal_content(contents, False) is convert.return_value
    convert.assert_called_once_with(contents, False)
