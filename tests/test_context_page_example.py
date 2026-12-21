import httpx
import pytest

from examples.product_fact_provenance.context_page import (
    MarkdownTooLarge,
    is_supported_page_url,
    parse_markdown_response,
)


REQUEST = httpx.Request("POST", "https://api.context.dev/v1/web/scrape")


@pytest.mark.parametrize(
    "url",
    [
        "https://www.example.com/products/mug",
        "https://example.com:443/products/coffee%20mug",
        "https://xn--bcher-kva.com/mug",
        "https://8.8.8.8/product",
        "https://[2606:4700:4700::1111]/product",
    ],
)
def test_accepts_supported_page_urls_without_resolving_them(url: str) -> None:
    assert is_supported_page_url(url)


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com/product",
        "https://reader@example.com/product",
        "https://example.com/product?signature=fixture",
        "https://example.com/product?",
        "https://example.com/product#section",
        "https://example.com/product#",
        "\nhttps://example.com/product",
        "https://exam\tple.com/product",
        "https://example.com/pro\x00duct",
        "https://example.com/pro\x7fduct",
        "https://example.com/pro\u202educt",
        "https://example.com\\product",
        "https://example.com:65536/product",
        "https://localhost./product",
        "https://printer.local/product",
        "https://service.internal./product",
        "https://router.home.arpa/product",
        "https://workstation/product",
        "https://127.0.0.1./product",
        "https://127.1/product",
        "https://2130706433/product",
        "https://0x7f.0.0.0x1/product",
        "https://10.10.0.1/product",
        "https://169.254.1.1/product",
        "https://100.64.0.1/product",
        "https://224.0.0.1/product",
        "https://[::1]/product",
        "https://[::ffff:127.0.0.1]/product",
        "https://[fe80::1%25zone]/product",
        "https://[fd00::100]/product",
    ],
)
def test_rejects_unsupported_page_urls_without_resolving_them(url: str) -> None:
    assert not is_supported_page_url(url)


def test_returns_requested_markdown_without_rewriting_quotes() -> None:
    markdown = "\n# Travel mug\n\nPressure-sealed lid, 750 mL.\n"
    response = httpx.Response(
        200,
        request=REQUEST,
        json={
            "url": "https://example.com/product",
            "markdown": {"requested": True, "success": True, "data": markdown},
            "html": {"requested": False, "success": None, "data": None},
        },
    )
    assert parse_markdown_response(response) == markdown


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {},
        {
            "markdown": {
                "requested": True,
                "success": False,
                "data": None,
                "error_code": "REQUEST_TIMEOUT",
            },
            "isPartial": True,
        },
        {"markdown": {"success": True, "data": " \n"}},
        {"markdown": {"success": True, "data": ["# Travel mug"]}},
        {"markdown": {"success": "true", "data": "# Travel mug"}},
    ],
)
def test_rejects_missing_or_unsuccessful_markdown(payload: object) -> None:
    response = httpx.Response(200, request=REQUEST, json=payload)
    with pytest.raises(ValueError, match="did not return usable Markdown"):
        parse_markdown_response(response)


def test_rejects_invalid_json() -> None:
    response = httpx.Response(200, request=REQUEST, content=b"not JSON")
    with pytest.raises(ValueError):
        parse_markdown_response(response)


def test_rejects_http_failure_before_reading_body() -> None:
    response = httpx.Response(429, request=REQUEST, content=b"not JSON")
    with pytest.raises(httpx.HTTPStatusError, match="429"):
        parse_markdown_response(response)


def test_enforces_utf8_byte_limit_without_truncating_markdown() -> None:
    markdown = "é" * 10_000
    response = httpx.Response(
        200, request=REQUEST, json={"markdown": {"success": True, "data": markdown}}
    )
    assert parse_markdown_response(response) == markdown

    oversized = httpx.Response(
        200,
        request=REQUEST,
        json={"markdown": {"success": True, "data": markdown + "x"}},
    )
    with pytest.raises(MarkdownTooLarge, match="exceeds 20,000 UTF-8 bytes"):
        parse_markdown_response(oversized)
