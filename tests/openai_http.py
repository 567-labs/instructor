"""Transport fixtures for the HTTP library used by the installed OpenAI SDK."""

import json
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from importlib import import_module
from typing import TYPE_CHECKING, Any

from openai import (
    AsyncAzureOpenAI,
    AsyncOpenAI,
    AzureOpenAI,
    DefaultAsyncHttpxClient as AsyncClient,
    DefaultHttpxClient as Client,
    OpenAI,
)
from pydantic import BaseModel

# The public SDK clients inherit from httpx.Client in 2.x and httpx2.Client in 3.x.
_transport = import_module(Client.__base__.__module__.split(".")[0])
MockTransport = _transport.MockTransport
Limits = _transport.Limits
Timeout = _transport.Timeout
if TYPE_CHECKING:
    from httpx import Request as Request, Response as Response
else:
    Request = _transport.Request
    Response = _transport.Response

__all__ = ["AsyncClient", "Client", "MockTransport", "Limits", "Timeout", "Request", "Response"]


@asynccontextmanager
async def connected(
    url: str,
    asynchronous: bool,
    handler: Callable[[Request], Response] | None = None,
    *,
    azure_version: str | None = None,
) -> AsyncGenerator[OpenAI | AsyncOpenAI]:
    transport = MockTransport(handler) if handler else None
    options: dict[str, Any] = (
        {"azure_endpoint": url, "api_version": azure_version} if azure_version else {"base_url": url}
    )
    options.update(api_key="local-only", max_retries=0)
    if asynchronous:
        cls = AsyncAzureOpenAI if azure_version else AsyncOpenAI
        async with cls(http_client=AsyncClient(trust_env=False, transport=transport), **options) as client:
            yield client
    else:
        cls = AzureOpenAI if azure_version else OpenAI
        with cls(http_client=Client(trust_env=False, transport=transport), **options) as client:
            yield client


def chat_reply(requests: list[dict[str, Any]], result: BaseModel) -> Callable[[Request], Response]:
    """Capture the wire request and send a matching Chat Completions reply."""
    from tests.coverage._openai import chat_completion, tool_call

    def send(request: Request) -> Response:
        assert request.url.path.endswith("/chat/completions")
        payload = json.loads(request.content)
        requests.append(payload)
        value = result.model_dump_json()
        calls = [tool_call(type(result).__name__, value)] if "tools" in payload else None
        reply = chat_completion(content=value, tool_calls=calls, finish_reason="stop")
        return Response(200, json={**reply.model_dump(exclude_none=True), "model": payload["model"]})

    return send
