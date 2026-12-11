import json
from copy import deepcopy
from itertools import groupby
from typing import Any

import pytest
from hypothesis import given, strategies as st
from openai.types import CompletionUsage
from pydantic import BaseModel

from instructor import ResponseSchema
from instructor.auto_client import supported_providers
from instructor.utils import (
    Provider,
    combine_system_messages,
    extract_json_from_codeblock,
    extract_json_from_stream,
    extract_json_from_stream_async,
    extract_system_messages,
    get_provider,
    merge_consecutive_messages,
    update_total_usage,
)
from tests.coverage._streams import async_items, partition


@pytest.mark.parametrize("fence", ["bare", "open", "closed"])
@given(st.text(max_size=32), st.lists(st.integers(), max_size=30))
async def test_extractors_ignore_prose_and_whitespace_across_arbitrary_chunks(fence, text, cuts):
    """ca4372f1, #995. Fragment boundaries can split escapes, quotes, or a Markdown fence."""
    value = {"key": text, "another_key": [{"key": {"key": text}}]}
    opening = "" if fence == "bare" else "```json\n, here"
    closing = "```\nWhat do you think?" if fence == "closed" else ""
    message = f"Here is the response\n{opening}\n{json.dumps(value, indent=2)}   \n{closing}"
    chunks = partition(message, cuts)
    assert json.loads(extract_json_from_codeblock(message)) == value
    sync = "".join(extract_json_from_stream(chunks))
    assert json.loads(sync) == value
    assert "".join([part async for part in extract_json_from_stream_async(async_items(chunks))]) == sync


@given(st.lists(st.tuples(st.sampled_from(["user", "assistant"]), st.text(min_size=1, max_size=20)), max_size=12))
def test_merge_preserves_turn_order_and_text(pairs):
    messages = [{"role": role, "content": text} for role, text in pairs]
    original = deepcopy(messages)
    expected = [
        {"role": role, "content": "\n\n".join(text for _, text in turns)}
        for role, turns in groupby(pairs, key=lambda pair: pair[0])
    ]
    assert merge_consecutive_messages(messages) == expected
    assert messages == original


@given(st.integers(0, 8))
def test_classproperty_follows_the_actual_owner(depth):
    """ab5b48dc. Class and instance access use the subclass without creating model fields."""

    class Root(ResponseSchema):
        item: int

    owner = Root
    for index in range(depth):
        owner = type(f"Child{index}", (owner,), {})
    assert owner.openai_schema["name"] == owner(item=2).anthropic_schema["name"] == owner.__name__
    assert Root.openai_schema["name"] == "Root" and list(owner.model_fields) == ["item"]


text = st.text(min_size=1, max_size=16)
block = st.fixed_dictionaries(
    {"type": st.just("text"), "text": text}, optional={"cache_control": st.just({"type": "ephemeral"})}
)
system = text | st.lists(block, max_size=4)


@given(existing=st.none() | system, new=system)
def test_system_message_composition_preserves_cache_control_and_ignores_other_turns(existing, new):
    """da537a6d. Merge explicit and inline instructions without losing a cache marker."""

    def blocks(value):
        return [{"type": "text", "text": value}] if isinstance(value, str) else value or []

    before = deepcopy((existing, new))
    parts = blocks(existing) + blocks(new)
    if existing is None:
        expected = new
    elif isinstance(existing, str) and isinstance(new, str):
        expected = existing + "\n\n" + new
    else:
        expected = parts
    assert combine_system_messages(existing, new) == expected
    unrelated = [{"role": "user", "content": "request"}, {"role": "assistant", "content": "ok"}]
    assert not extract_system_messages(unrelated)
    turns = [{"role": "system", "content": existing}, *unrelated, {"role": "system", "content": new}]
    assert extract_system_messages(turns) == parts
    assert (existing, new) == before


def test_invalid_system_message_is_rejected():
    invalid: Any = 123
    with pytest.raises(ValueError):
        combine_system_messages(invalid, "new")


def test_update_total_usage_preserves_openai_usage_subclass():
    class LiteLLMUsage(CompletionUsage):
        def get(self, key, default=None):
            return getattr(self, key, default)

    class Response(BaseModel):
        usage: LiteLLMUsage

    response_usage = LiteLLMUsage(prompt_tokens=3, completion_tokens=4, total_tokens=7)
    total_usage = CompletionUsage(prompt_tokens=10, completion_tokens=20, total_tokens=30)
    response = Response(usage=response_usage)

    updated = update_total_usage(response, total_usage)

    assert updated is response
    assert response.usage is response_usage
    assert isinstance(response.usage, LiteLLMUsage)
    assert response.usage.get("total_tokens") == 37
    assert response.usage.prompt_tokens == 13
    assert response.usage.completion_tokens == 24


def test_all_supported_provider_names_resolve_to_their_host():
    provider_urls = {
        "openai": "https://api.openai.com/v1",
        "azure": "https://example.openai.azure.com",
        "azure_openai": "https://example.openai.azure.com",
        "anyscale": "https://api.endpoints.anyscale.com/v1",
        "databricks": "https://dbc-databricks.com",
        "anthropic": "https://api.anthropic.com",
        "google": "https://generativelanguage.googleapis.com",
        "gemini": "https://gemini.googleapis.com",
        "generative-ai": "https://generative-ai.googleapis.com",
        "vertexai": "https://vertexai.googleapis.com",
        "mistral": "https://api.mistral.ai",
        "cohere": "https://api.cohere.ai",
        "perplexity": "https://api.perplexity.ai",
        "groq": "https://api.groq.com",
        "writer": "https://api.writer.com",
        "bedrock": "https://bedrock.aws.amazon.com",
        "cerebras": "https://api.cerebras.ai",
        "deepseek": "https://api.deepseek.com",
        "fireworks": "https://api.fireworks.ai",
        "ollama": "http://localhost:11434",
        "openrouter": "https://openrouter.ai",
        "xai": "https://api.x.ai",
        "litellm": "https://litellm.ai",
        "together": "https://api.together.xyz/v1",
    }
    from instructor.v2.core.openai_endpoints import OPENAI_ENDPOINTS
    from instructor.v2.core.provider_specs import ALIAS_TO_PROVIDER

    provider_urls.update((p.value, endpoint.base_url) for p, endpoint in OPENAI_ENDPOINTS.items())
    assert set(supported_providers) == set(provider_urls)
    for name, url in provider_urls.items():
        expected = ALIAS_TO_PROVIDER["azure"] if name == "azure" else Provider(name)
        assert get_provider(url) is expected
