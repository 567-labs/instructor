import openai
import pytest
import yaml
from hypothesis import given, strategies as st

from scripts import make_sitemap as index
from tests.openai_http import AsyncClient, MockTransport, chat_reply


@given(st.lists(st.sampled_from(["/guide", "local.md#part", "//example.invalid", "../../private.md", "#here"])))
def test_references_are_unique_existing_pages(links):
    pages = {"guide/index.md": "", "a/local.md": ""}
    found = index.references("a/home.md", links, pages)
    assert ("guide/index.md" in found) == ("/guide" in links)
    assert ("a/local.md" in found) == ("local.md#part" in links)
    assert found == sorted(set(found).intersection(pages))


async def test_sitemap_requires_opt_in_and_reuses_only_complete_results(tmp_path, monkeypatch):
    page, output = tmp_path / "page.md", tmp_path / "index.yaml"
    page.write_text("---\ntags: [demo]\n---\n# Local title\n", encoding="utf-8")
    args = str(tmp_path), str(output)
    calls = []
    summary = index.Summary(summary="Example", keywords=[], topics=[], ai_references=["invented.md"])
    original = openai.AsyncOpenAI.__init__

    def connect(client, *, api_key):
        http = AsyncClient(transport=MockTransport(chat_reply(calls, summary)), trust_env=False)
        original(client, api_key=api_key, http_client=http, base_url="https://example.invalid")

    monkeypatch.setattr(openai.AsyncOpenAI, "__init__", connect)
    await index.generate_sitemap(*args)
    local = yaml.safe_load(output.read_text())["page.md"]
    assert local["summary"] == "Local title" and local["keywords"] == ["demo"] and not calls
    await index.generate_sitemap(*args, api_key="local", analyze=True)
    await index.generate_sitemap(*args, analyze=True)
    assert len(calls) == 1
    row = yaml.safe_load(output.read_text())["page.md"]
    assert row["summary"] == "Example" and not row["ai_references"]

    previous = output.read_bytes()
    page.write_text("# Changed", encoding="utf-8")

    def fail(**_):
        raise RuntimeError("no provider")

    monkeypatch.setattr(openai, "AsyncOpenAI", fail)
    with pytest.raises(RuntimeError, match="no provider"):
        await index.generate_sitemap(*args, analyze=True)
    assert output.read_bytes() == previous
