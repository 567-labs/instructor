"""Public Decisions URLs. Keep expectations independent of the runtime registry."""

from typing import NamedTuple
from urllib.parse import urlsplit

import httpx

import instructor


class Route(NamedTuple):
    provider: str
    model: str
    url: str

    @property
    def path(self) -> str:
        return urlsplit(self.url).path

    def connect(self, transport, key="local-only", **options):
        return instructor.from_provider(
            f"{self.provider}/{self.model}",
            mode=instructor.Mode.DECISIONS,
            async_client=isinstance(transport, httpx.AsyncClient),
            http_client=transport,
            api_key=key,
            **options,
        )

    def request(self, body, key="local-only"):
        return {
            "method": "POST",
            "path": self.path,
            "authorization": f"Bearer {key}",
            "body": {"model": self.model, **body},
        }


TYPESAFE = Route("typesafe", "jev-latest", "https://api.typesafe.ai/v1/systemone")
OPENROUTER = Route("openrouter", "typesafe/jev-1.13", "https://openrouter.ai/api/alpha/decisions")
OPENAI = Route("openai", "gpt-6-luna", "https://api.openai.com/v1/decisions")
ROUTES = (TYPESAFE, OPENROUTER, OPENAI)
