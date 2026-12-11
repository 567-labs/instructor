from __future__ import annotations

import os
from typing import NoReturn

import pytest
from openai import OpenAIError
from openai.types.chat import ChatCompletionUserMessageParam
from pydantic import ValidationError

from instructor import from_provider
from instructor.core.exceptions import ClientError, ConfigurationError, InstructorRetryException
from instructor.models import _EXAMPLES
from tests._models import User, turn
from tests.coverage._streams import resolve

USER_EXTRACTION_PROMPT: ChatCompletionUserMessageParam = {
    "role": "user",
    "content": "Ivan is 28 and lives in Singapore. Extract it as a user object",
}

PROVIDERS = [
    _EXAMPLES[key]
    for key in "anthropic google openai azure_openai mistral cohere perplexity groq writer cerebras deepseek fireworks".split()
] + ["vertexai/gemini-3-flash"]  # Legacy Vertex SDK


def should_skip_provider_exception(exc: Exception) -> bool:
    """Return True for provider failures caused by local environment setup."""
    if isinstance(exc, (ClientError, ConfigurationError, ImportError)):
        return True
    if isinstance(exc, OpenAIError):
        return "api_key client option must be set" in str(exc).lower()
    if type(exc) is ValueError or (type(exc).__module__.startswith("cohere.") and type(exc).__name__ == "ApiError"):
        message = str(exc).lower()
        return any(marker in message for marker in ("api key", "api_key", "project id is required"))
    if isinstance(exc, InstructorRetryException):
        message = str(exc).lower()
        return any(
            marker in message
            for marker in (
                "api key",
                "authentication",
                "connection",
                "connect",
                "quota",
                "rate limit",
                "resource_exhausted",
            )
        )
    return False


def skip_or_raise_provider_exception(provider_string: str, exc: Exception) -> NoReturn:
    if should_skip_provider_exception(exc):
        pytest.skip(f"Provider {provider_string} unavailable ({type(exc).__name__})")
    raise exc


@pytest.mark.parametrize(
    "exception_type, message, should_skip",
    [
        ("value", "Missing key inputs argument: provide api_key", True),
        ("cohere", "The client must be instantiated with CO_API_KEY", True),
        (
            "openai",
            "The api_key client option must be set either by passing api_key to the client or by setting the OPENAI_API_KEY environment variable",
            True,
        ),
        ("value", "Invalid response format", False),
        ("cohere", "The requested model is unavailable", False),
        ("openai", "The requested model is unavailable", False),
    ],
    ids=["google-credentials", "cohere-credentials", "openai-credentials", "value-error", "api-error", "openai-error"],
)
def test_skip_or_raise_provider_exception(exception_type, message, should_skip):
    if exception_type == "cohere":
        api_error = pytest.importorskip("cohere.core.api_error").ApiError
        exc = api_error(body=message)
    elif exception_type == "openai":
        exc = OpenAIError(message)
    else:
        exc = ValueError(message)
    expected = pytest.skip.Exception if should_skip else type(exc)

    with pytest.raises(expected):
        skip_or_raise_provider_exception("provider/model", exc)


def test_validation_error_with_api_key_is_not_skipped() -> None:
    with pytest.raises(ValidationError) as error:
        User.model_validate({"api_key": "present-but-not-a-user"})

    assert not should_skip_provider_exception(error.value)
    with pytest.raises(ValidationError):
        skip_or_raise_provider_exception("provider/model", error.value)


def require_provider(provider: str) -> None:
    if os.getenv("INSTRUCTOR_ENV") == "CI" and provider.partition("/")[0] not in {"cohere", "google", "openai"}:
        pytest.skip(f"Skipping {provider} on CI")


@pytest.mark.parametrize("provider_string", PROVIDERS)
@pytest.mark.llm
async def test_user_extraction(own_sdk, provider_string, asynchronous):
    require_provider(provider_string)
    try:
        client = from_provider(provider_string, async_client=asynchronous)
        await own_sdk(client.client)
        call = client.chat.completions.create(messages=[USER_EXTRACTION_PROMPT], response_model=User)
        user = await resolve(call, asynchronous)
    except Exception as exc:
        skip_or_raise_provider_exception(provider_string, exc)
    assert isinstance(user, User)
    assert (user.name.lower(), user.age) == ("ivan", 28)


@pytest.mark.llm
async def test_additional_kwargs_passed(own_sdk):
    """Test that additional kwargs are passed to provider."""

    if os.getenv("INSTRUCTOR_ENV") == "CI" or not os.getenv("ANTHROPIC_API_KEY"):
        raise pytest.skip.Exception("Skipping live Anthropic test without credentials")

    client = from_provider(_EXAMPLES["anthropic"], max_tokens=10)
    await own_sdk(client.client)
    with pytest.raises(InstructorRetryException, match="The output is incomplete due to a max_tokens length limit"):
        client.chat.completions.create(messages=turn("Generate a sentence with 20 characters"), response_model=str)
