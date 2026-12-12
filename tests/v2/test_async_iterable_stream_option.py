from __future__ import annotations

import json
import threading
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from openai import AsyncOpenAI
from pydantic import BaseModel

import instructor
from tests import openai_http as httpx


class Item(BaseModel):
    value: int


@dataclass
class CollectionEndpoint:
    url: str = ""
    requests: list[dict[str, Any]] = field(default_factory=list)


@pytest.fixture
def collection_endpoint() -> Iterator[CollectionEndpoint]:
    endpoint = CollectionEndpoint()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            endpoint.requests.append(request)
            function = {
                "name": request["tools"][0]["function"]["name"],
                "arguments": json.dumps({"tasks": [{"value": 7}]}),
            }
            common = {"id": "chatcmpl-local", "created": 0, "model": "local"}
            tool_call = {"id": "call_local", "type": "function", "function": function}
            if request.get("stream", False):
                chunk = {
                    **common,
                    "object": "chat.completion.chunk",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": None,
                            "delta": {
                                "role": "assistant",
                                "tool_calls": [{"index": 0, **tool_call}],
                            },
                        }
                    ],
                }
                body = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode()
                content_type = "text/event-stream"
            else:
                body = json.dumps(
                    {
                        **common,
                        "object": "chat.completion",
                        "choices": [
                            {
                                "index": 0,
                                "finish_reason": "tool_calls",
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "tool_calls": [tool_call],
                                },
                            }
                        ],
                    }
                ).encode()
                content_type = "application/json"
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002, ARG002
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    endpoint.url = f"http://127.0.0.1:{server.server_port}/v1"
    try:
        yield endpoint
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("client_options", "call_options", "expected_stream"),
    [
        ({}, {}, True),
        ({}, {"stream": False}, False),
        ({}, {"stream": True}, True),
        ({"stream": False}, {}, False),
        ({"stream": False}, {"stream": False}, False),
        ({"stream": False}, {"stream": True}, True),
        ({"stream": True}, {}, True),
        ({"stream": True}, {"stream": False}, False),
        ({"stream": True}, {"stream": True}, True),
    ],
)
async def test_async_iterable_respects_stream_option(
    collection_endpoint: CollectionEndpoint,
    client_options: dict[str, Any],
    call_options: dict[str, Any],
    expected_stream: bool,
) -> None:
    completions: list[Any] = []
    arguments: list[dict[str, Any]] = []
    async with AsyncOpenAI(
        api_key="local-only",
        base_url=collection_endpoint.url,
        max_retries=0,
        http_client=httpx.AsyncClient(trust_env=False),
    ) as sdk:
        client = instructor.from_openai(sdk, **client_options)
        client.on("completion:response", completions.append)
        client.on("completion:kwargs", lambda **kwargs: arguments.append(kwargs))
        result = await client.create(
            model="local",
            messages=[{"role": "user", "content": "Extract 7."}],
            response_model=Iterable[Item],
            max_retries=0,
            **call_options,
        )
        if expected_stream:
            values = [item async for item in result]
        else:
            assert isinstance(result, list)
            assert len(collection_endpoint.requests) == 1
            assert result._raw_response is completions[0]
            values = result

        assert values == [Item(value=7)]
        assert len(collection_endpoint.requests) == 1
        assert collection_endpoint.requests[0]["stream"] is expected_stream
        assert len(arguments) == len(completions) == 1
        assert arguments[0]["stream"] is expected_stream
