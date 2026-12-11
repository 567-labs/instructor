from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest

from tests._http_server import QuietHandler, serve


@dataclass
class DecisionEndpoint:
    url: str = ""
    response: Any = field(default_factory=dict)
    response_body: bytes | None = None
    status: int = 200
    calls: list[dict[str, Any]] = field(default_factory=list)


@pytest.fixture
def decision_endpoint() -> Iterator[DecisionEndpoint]:
    endpoint = DecisionEndpoint()

    class Handler(QuietHandler):
        def parse_request(self) -> bool:
            if not super().parse_request():
                return False
            self.record: dict[str, Any] = {
                "method": self.command,
                "path": self.path,
                "authorization": self.headers.get("Authorization"),
                "body": None,
            }
            endpoint.calls.append(self.record)
            return True

        def do_POST(self) -> None:
            self.record["body"] = self.read_json()
            body = endpoint.response if endpoint.response_body is None else endpoint.response_body
            self.send_json(body, endpoint.status)

    with serve(Handler) as url:
        endpoint.url = url
        yield endpoint


@pytest.fixture
async def http_client(asynchronous: bool) -> AsyncIterator[httpx.Client | httpx.AsyncClient]:
    if asynchronous:
        async with httpx.AsyncClient(trust_env=False) as http:
            yield http
    else:
        with httpx.Client(trust_env=False) as http:
            yield http
