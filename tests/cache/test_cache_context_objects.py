"""Opaque validation policies must not share a lossy JSON cache identity."""

from inspect import isawaitable
from typing import Any

import httpx
import pytest
from openai import AsyncOpenAI, OpenAI
from pydantic import BaseModel, Field, ValidationInfo, field_validator

import instructor
from instructor.cache import AutoCache


class Policy(BaseModel):
    allowed: int = Field(exclude=True)


class Answer(BaseModel):
    value: int

    @field_validator("value")
    @classmethod
    def check_policy(cls, value: int, info: ValidationInfo) -> int:
        if info.context and value != info.context["policy"].allowed:
            raise ValueError("value is not allowed by the current policy")
        return value


@pytest.mark.parametrize("async_client", [False, True])
@pytest.mark.asyncio
async def test_context_models_do_not_reuse_another_policy_response(
    async_client: bool,
) -> None:
    calls: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(
            200,
            json={
                "id": "local",
                "object": "chat.completion",
                "created": 0,
                "model": "local",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": f'{{"value": {len(calls)}}}',
                        },
                    }
                ],
            },
        )

    transport = httpx.MockTransport(respond)
    sdk = (
        AsyncOpenAI(api_key="local", http_client=httpx.AsyncClient(transport=transport))
        if async_client
        else OpenAI(api_key="local", http_client=httpx.Client(transport=transport))
    )
    client = instructor.from_openai(sdk, mode=instructor.Mode.JSON)
    cache = AutoCache()

    async def ask(policy: Policy) -> Any:
        result = client.create(
            model="local",
            response_model=Answer,
            messages=[{"role": "user", "content": "answer"}],
            context={"policy": policy},
            cache=cache,
            max_retries=0,
        )
        return await result if isawaitable(result) else result

    try:
        assert (await ask(Policy(allowed=1))).value == 1
        assert (await ask(Policy(allowed=2))).value == 2
        assert len(calls) == 2
    finally:
        if isinstance(sdk, AsyncOpenAI):
            await sdk.close()
        else:
            sdk.close()
