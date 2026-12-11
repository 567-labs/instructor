from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import httpx
import pytest

import instructor
from tests._http_server import QuietHandler, serve
from tests.v2.decisions._routes import ROUTES, TYPESAFE, Route


@dataclass
class DecisionEndpoint:
    url: str = ""
    response: Any = field(default_factory=dict)
    status: int = 200
    calls: list[dict[str, Any]] = field(default_factory=list)

    def connect(self, route: Route, transport, key="local-only", **options):
        return instructor.from_provider(
            f"{route.provider}/{route.model}",
            mode=instructor.Mode.DECISIONS,
            async_client=isinstance(transport, httpx.AsyncClient),
            endpoint=self.url + route.path,
            http_client=transport,
            api_key=key,
            **options,
        )


@pytest.fixture(scope="session", params=ROUTES, ids=lambda r: r.provider)
def route(request) -> Route:
    return request.param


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
            self.send_json(endpoint.response, endpoint.status)

    with serve(Handler) as url:
        endpoint.url = url
        yield endpoint


@pytest.fixture
async def http_client(asynchronous, own_sdk):
    factory = httpx.AsyncClient if asynchronous else httpx.Client
    return await own_sdk(factory(trust_env=False))


@pytest.fixture
def jev(decision_endpoint):
    with httpx.Client(trust_env=False) as http, decision_endpoint.connect(TYPESAFE, http) as client:
        yield client
