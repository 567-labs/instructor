"""Use an explicitly selected public product page as the evidence source."""

import argparse
import os
import re
from ipaddress import IPv6Address, ip_address
from unicodedata import category
from urllib.parse import urlsplit

import httpx

from examples.product_fact_provenance.run import extract_product_facts


MAX_MARKDOWN_BYTES = 20_000
DNS_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
NON_PUBLIC_SUFFIXES = (
    ".alt",
    ".example",
    ".home.arpa",
    ".internal",
    ".invalid",
    ".lan",
    ".local",
    ".localdomain",
    ".localhost",
    ".onion",
    ".test",
)


class MarkdownTooLarge(ValueError):
    """The source exceeds the example's model input limit."""


def is_supported_page_url(url: str) -> bool:
    """Check URL syntax and literal addresses without making a DNS request."""
    if any(char in url for char in "?#\\") or any(
        char.isspace() or category(char) in {"Cc", "Cf"} for char in url
    ):
        return False

    try:
        page = urlsplit(url)
        host = page.hostname
        if (
            page.scheme != "https"
            or not host
            or page.username is not None
            or "%" in host
            or page.netloc.endswith(":")
            or page.port == 0
        ):
            return False
    except ValueError:
        return False

    host = host.removesuffix(".")
    try:
        address = ip_address(host)
    except ValueError:
        labels = host.split(".")
        return (
            not page.netloc.startswith("[")
            and len(host) <= 253
            and len(labels) > 1
            and labels[-1][:1].isalpha()
            and all(DNS_LABEL.fullmatch(label) for label in labels)
            and not f".{host}".endswith(NON_PUBLIC_SUFFIXES)
        )

    if isinstance(address, IPv6Address):
        if address.is_site_local:
            return False
        if address.ipv4_mapped is not None:
            address = address.ipv4_mapped
    return address.is_global and not address.is_multicast and not address.is_reserved


def parse_markdown_response(response: httpx.Response) -> str:
    """Validate a scrape response and return its original Markdown."""
    response.raise_for_status()
    payload = response.json()
    result = payload.get("markdown") if isinstance(payload, dict) else None
    if isinstance(result, dict) and result.get("success") is True:
        markdown = result.get("data")
        if isinstance(markdown, str) and markdown.strip():
            if len(markdown.encode("utf-8")) > MAX_MARKDOWN_BYTES:
                raise MarkdownTooLarge(
                    f"Markdown exceeds {MAX_MARKDOWN_BYTES:,} UTF-8 bytes. Try a smaller page."
                )
            return markdown
    raise ValueError("Context.dev did not return usable Markdown.")


def fetch_markdown(url: str, api_key: str) -> str:
    """Read only the Markdown output from Context.dev."""
    response = httpx.post(
        "https://api.context.dev/v1/web/scrape",
        json={
            "url": url,
            "formats": {"markdown": True},
            "sharedParams": {"mainContentOnly": True},
        },
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=30.0,
    )
    return parse_markdown_response(response)


def main() -> None:
    """Read one product page and print its facts and exact-quote evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="Public HTTPS product page URL")
    args = parser.parse_args()

    if not is_supported_page_url(args.url):
        parser.error(
            "Provide a public HTTPS URL without credentials, a query, or a fragment."
        )

    context_key = os.environ.get("CONTEXT_DEV_API_KEY", "").strip()
    if not context_key:
        parser.error("Set CONTEXT_DEV_API_KEY before running this example.")
    if not os.environ.get("OPENAI_API_KEY", "").strip():
        parser.error("Set OPENAI_API_KEY before running this example.")

    try:
        markdown = fetch_markdown(args.url, context_key)
    except httpx.HTTPStatusError as exc:
        parser.exit(1, f"Context.dev returned HTTP {exc.response.status_code}.\n")
    except httpx.RequestError:
        parser.exit(1, "Could not complete the Context.dev request.\n")
    except MarkdownTooLarge as exc:
        parser.exit(1, f"{exc}\n")
    except ValueError:
        parser.exit(1, "Context.dev did not return usable Markdown.\n")

    result = extract_product_facts({args.url: markdown})
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
