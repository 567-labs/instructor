"""Behavior tests for the small Anthropic v2 support modules."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import anthropic
import pytest
from hypothesis import given, settings, strategies as st

from instructor.v2.core.client import AsyncInstructor, Instructor
from instructor.v2.core.mode import Mode
from instructor.v2.core.multimodal import PDF, Audio, Image, ImageWithCacheControl
from instructor.v2.core.providers import Provider
from instructor.v2.providers.anthropic import client as anthropic_client, multimodal, templating
from tests._models import User, turn
from tests.coverage._anthropic import message, sdk_httpx, tool
from tests.coverage._streams import resolve
from tests.v2._modes import mode_warning


@pytest.mark.parametrize("source", [None, object(), "x" * 5000])
def test_unusable_local_pdf_sources_return_none(source: Any) -> None:
    assert multimodal._read_local_pdf(source) is None


@settings(max_examples=10)
@given(beta=st.booleans(), limit=st.integers(1, 4096))
async def test_anthropic_factory_binds_the_requested_endpoint(asynchronous, beta, limit):
    """d15209a4, 503904a3. Beta selects the right endpoint and preserves the SDK's async contract."""

    cls = anthropic.AsyncAnthropic if asynchronous else anthropic.Anthropic
    http = sdk_httpx.AsyncClient if asynchronous else sdk_httpx.Client
    sdk = cls(api_key="unit", base_url="https://anthropic.invalid", http_client=http(trust_env=False))
    select = Mock(side_effect=lambda **kw: kw["func"])
    try:
        with patch.object(anthropic_client, "patch_v2", select), mode_warning(Mode.ANTHROPIC_JSON):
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


@pytest.mark.parametrize("host", ["bedrock", "bedrock-signed", "vertex"])
async def test_anthropic_wraps_hosted_messages(host, asynchronous, own_sdk, monkeypatch):
    expected = {"name": "Jason", "age": 25}
    signed = host == "bedrock-signed"
    if signed:
        pytest.importorskip("boto3")
        monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)

    def reply(request):
        assert request.url.path == path
        auth = request.headers["authorization"]
        if signed:
            assert auth.startswith("AWS4-HMAC-SHA256 Credential=unit/") and "/us-east-1/bedrock/aws4_request" in auth
            assert request.headers["x-amz-security-token"] == "session"
        else:
            assert auth == "Bearer unit"
        assert json.loads(request.content)["tools"][0]["name"] == "User"
        result = message(tool("User", expected), stop_reason="tool_use")
        return sdk_httpx.Response(200, json=result.model_dump(exclude_none=True))

    http = sdk_httpx.AsyncClient if asynchronous else sdk_httpx.Client
    client = http(transport=sdk_httpx.MockTransport(reply), trust_env=False)
    url = "https://anthropic.invalid"
    if host != "vertex":
        path = "/model/claude-local/invoke"
        bedrock = anthropic.AsyncAnthropicBedrock if asynchronous else anthropic.AnthropicBedrock
        key, access, session = (None, "unit", "session") if signed else ("unit", None, None)
        sdk = bedrock(
            aws_region="us-east-1",
            api_key=key,
            aws_access_key=access,
            aws_secret_key=access,
            aws_session_token=session,
            base_url=url,
            http_client=client,
        )
    else:
        path = "/projects/unit/locations/us-east5/publishers/anthropic/models/claude-local:rawPredict"
        vertex = anthropic.AsyncAnthropicVertex if asynchronous else anthropic.AnthropicVertex
        sdk = vertex(region="us-east5", project_id="unit", access_token="unit", base_url=url, http_client=client)
    wrapped = anthropic_client.from_anthropic(await own_sdk(sdk), model="claude-local")
    user = await resolve(wrapped.messages.create(User, turn("Jason is 25")), asynchronous)
    assert isinstance(user, User) and user.model_dump() == expected


def test_anthropic_multimodal_encodes_remote_image(monkeypatch):
    url = "https://example.test/diagram.png"
    fetch = Mock(return_value="aW1hZ2U=")
    monkeypatch.setattr(Image, "url_to_base64", staticmethod(fetch))
    image = Image.from_url(url)
    assert (
        image.to_anthropic()
        == image.to_anthropic()
        == {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "aW1hZ2U="}}
    )
    fetch.assert_called_once_with(url)
    assert image.data == "aW1hZ2U="


def test_anthropic_pdf_reads_local_path_without_network(tmp_path):
    """A directly constructed PDF reads the file on first use."""
    path = tmp_path / "local.pdf"
    data = b"%PDF-1.7\nlocal\n%%EOF\n"
    path.write_bytes(data)
    pdf = PDF(source=path)
    assert pdf.data is None
    encoded = base64.b64encode(data).decode()
    source = {"type": "base64", "media_type": "application/pdf", "data": encoded}
    assert multimodal.pdf_to_anthropic(pdf) == {"type": "document", "source": source}
    assert pdf.data == encoded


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
