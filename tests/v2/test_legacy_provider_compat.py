from importlib import import_module

import pytest

BOTH = ("anthropic", "bedrock", "cerebras", "cohere", "gemini", "mistral", "perplexity", "writer", "xai")


def test_legacy_provider_modules_remain_importable():
    for provider in (*BOTH, "azure", "fireworks", "genai", "groq", "vertexai"):
        import_module(f"instructor.providers.{provider}.client")
    for provider in (*BOTH, "openai"):
        import_module(f"instructor.providers.{provider}.utils")


@pytest.mark.parametrize(
    "provider, target, symbol",
    [
        ("openai", "handlers", "reask_tools"),
        ("anthropic", "handlers", "combine_system_messages"),
        ("gemini", "utils", "map_to_gemini_function_schema"),
    ],
)
def test_legacy_provider_utils_forward_to_v2_symbols(provider, target, symbol):
    old = import_module(f"instructor.providers.{provider}.utils")
    new = import_module(f"instructor.v2.providers.{provider}.{target}")
    assert getattr(old, symbol) is getattr(new, symbol)
