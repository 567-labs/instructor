import json

import pytest
from hypothesis import example, given, strategies as st
from openai.types import CompletionUsage
from pydantic import BaseModel

from instructor import ResponseSchema
from instructor.auto_client import supported_providers
from instructor.utils import (
    Provider,
    extract_json_from_codeblock,
    extract_json_from_stream,
    extract_json_from_stream_async,
    get_provider,
    update_total_usage,
)
from tests.coverage._openai import chat_completion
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


class GatewayUsage(CompletionUsage):
    def get(self, key, default=None):
        return getattr(self, key, default)


class GatewayReply(BaseModel):
    usage: GatewayUsage


@pytest.mark.parametrize("reply", [chat_completion, GatewayReply])
@example(11, 7, 5, 3)
@example(3, 4, 10, 20)
@given(*[st.integers(0, 10**6)] * 4)
def test_accounting_keeps_gateway_usage_methods_and_identity(reply, prompt, output, previous_in, previous_out):
    """6b969d2b. LiteLLM and other gateways can extend the OpenAI usage record."""
    usage = GatewayUsage(prompt_tokens=prompt, completion_tokens=output, total_tokens=prompt + output)
    total = CompletionUsage(
        prompt_tokens=previous_in, completion_tokens=previous_out, total_tokens=previous_in + previous_out
    )
    response = reply(usage=usage)
    assert update_total_usage(response, total) is response
    assert response.usage is usage
    assert usage.get("prompt_tokens") == prompt + previous_in
    assert usage.get("completion_tokens") == output + previous_out
    assert usage.get("total_tokens") == total.total_tokens == prompt + previous_in + output + previous_out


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
