from __future__ import annotations

import json
from copy import deepcopy
from itertools import permutations
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx
import pytest
from pydantic import BaseModel, Field, ValidationError, ValidationInfo, field_validator

import instructor
from tests.coverage._streams import resolve
from tests.v2.decisions._routes import ROUTES

PROVIDERS = [(provider, model, urlsplit(url).path) for provider, model, url in ROUTES]


class Decision(BaseModel):
    action: Literal["allow", "review", "block"] = Field(description="Apply {{ policy.name }} to {{ item.text }}")

    @field_validator("action")
    @classmethod
    def permitted_by_context(cls, value: str, info: ValidationInfo) -> str:
        if info.context is None:
            raise ValueError("Decision validation requires context")
        if value not in info.context["policy"]["allowed"]:
            raise ValueError(f"{value} is forbidden by {info.context['policy']['name']}")
        return value


CONTEXT: dict[str, Any] = {
    "policy": {"name": "moderation", "allowed": ["allow", "review", "block"]},
    "item": {"text": "a disputed comment", "tags": ["public", "discussion"]},
}


def decision_response(provider: str, action: str = "review") -> dict[str, Any]:
    usage: dict[str, Any] = {"input_tokens": 17, "output_tokens": 2}
    if provider == "openrouter":
        usage["cost"] = 0.0042
    if provider == "openai":
        return {
            "model": "gpt-6-luna",
            "usage": usage,
            "answers": [
                {
                    "name": "action",
                    "type": "choice",
                    "choice": action,
                    "confidence": 0.8,
                    "probabilities": [{"value": action, "probability": 0.8}],
                }
            ],
            "metadata": {"provider": provider, "trace": ["opaque", {"attempt": 1}]},
        }
    return {
        "id": f"{provider}-request",
        "model": f"{provider}-resolved-model",
        "answers": {
            "action": {
                "type": "choice",
                "choice": action,
                "probabilities": {choice: 0.8 if choice == action else 0.1 for choice in ("allow", "review", "block")},
                "confidence": 0.8,
            }
        },
        "usage": usage,
        "metadata": {"provider": provider, "trace": ["opaque", {"attempt": 1}]},
    }


def request_body(provider: str, model: str, context: dict[str, Any]) -> dict[str, Any]:
    instructions = f"Apply {context['policy']['name']} to {context['item']['text']}"
    if provider == "openai":
        return {
            "model": model,
            "input": json.dumps(context, ensure_ascii=False),
            "questions": [
                {
                    "name": "action",
                    "type": "choice",
                    "instructions": instructions,
                    "choices": [{"value": choice} for choice in ("allow", "review", "block")],
                }
            ],
        }
    return {
        "model": model,
        "state": context,
        "questions": {
            "action": {
                "type": "choice",
                "instructions": instructions,
                "criteria": {choice: None for choice in ("allow", "review", "block")},
            }
        },
    }


@pytest.fixture(params=PROVIDERS, ids=lambda row: row[0])
def route(request):
    return request.param


@pytest.fixture
def connect(decision_endpoint, http_client, asynchronous):
    """Verify the entire wire request on every call, including unsuccessful ones."""

    def bind(route, *, key="explicit", environment=False, **options):
        provider, model, path = route
        if not environment:
            options["api_key"] = key
        client = instructor.from_provider(
            f"{provider}/{model}",
            mode=instructor.Mode.DECISIONS,
            async_client=asynchronous,
            http_client=http_client,
            endpoint=decision_endpoint.url + path,
            **options,
        )

        async def send(context=None, *, raw=False):
            context = deepcopy(CONTEXT) if context is None else context
            before = deepcopy(context)
            start = len(decision_endpoint.calls)
            call = client.create_with_completion if raw else client.create
            try:
                return await resolve(call(response_model=Decision, context=context), asynchronous)
            finally:
                assert context == before
                assert decision_endpoint.calls[start:] == [
                    {
                        "method": "POST",
                        "path": path,
                        "authorization": "Bearer " + key,
                        "body": request_body(provider, model, before),
                    }
                ]

        return send

    return bind


async def test_timeout_overrides_are_local_to_the_request(route, connect, http_client, decision_endpoint, asynchronous):
    decision_endpoint.response = decision_response(route[0])
    http_client.timeout = httpx.Timeout(9.0)
    borrowed = http_client.timeout
    observed = []

    def record(request):
        observed.append(dict(request.extensions["timeout"]))

    async def async_record(request):
        record(request)

    http_client.event_hooks["request"].append(async_record if asynchronous else record)
    default = connect(route)
    limit = connect(route, timeout=1.75)
    unlimited = connect(route, timeout=None)
    for send in (default, limit, unlimited, default):
        assert (await send()).action == "review"
        assert http_client.timeout is borrowed and borrowed == httpx.Timeout(9.0)
    assert observed == [httpx.Timeout(seconds).as_dict() for seconds in (9.0, 1.75, None, 9.0)]


async def test_explicit_and_environment_keys_survive_rotation(monkeypatch, route, connect, decision_endpoint):
    for provider, _, _ in PROVIDERS:
        monkeypatch.setenv(f"{provider.upper()}_API_KEY", f"{provider}-environment")
    explicit = connect(route)
    env = connect(route, environment=True, key=route[0] + "-environment")
    for provider, _, _ in PROVIDERS:
        monkeypatch.setenv(f"{provider.upper()}_API_KEY", "rotated")
    decision_endpoint.response = decision_response(route[0], "allow")
    for send in (explicit, env, explicit):
        assert (await send()).action == "allow"


@pytest.mark.parametrize("order", list(permutations(range(len(PROVIDERS)), 2)))
async def test_alternating_clients_isolate_context_auth_and_response(order, connect, decision_endpoint):
    clients = [connect(row, key=row[0]) for row in PROVIDERS]
    schema = Decision.model_json_schema()
    retained = []
    for n, index in enumerate(order * 2):
        action = ("review", "allow", "block", "review")[n]
        context = deepcopy(CONTEXT)
        context["policy"] = {"name": f"policy-{n}", "allowed": [action]}
        context["item"]["tags"].append(f"request-{n}")
        context["item"]["text"] = f"comment {n}"
        response = decision_response(PROVIDERS[index][0], action)
        response["id"] = f"request-{n}"
        decision_endpoint.response = deepcopy(response)
        result, raw = await clients[index](context, raw=True)
        assert decision_endpoint.response == response and type(result) is Decision
        retained.append((result, raw, action, response))
    for result, raw, action, response in retained:
        assert result.model_dump() == {"action": action} and raw == response
    assert Decision.model_json_schema() == schema


@pytest.mark.parametrize("response", [None, [], "wrong", {"answers": []}])
async def test_malformed_envelope_fails_without_fallback(response, route, connect, decision_endpoint):
    decision_endpoint.response = response
    send = connect(route)
    with pytest.raises(ValueError, match="[Dd]ecision response must contain an answers (object|array)|answer count"):
        await send()


@pytest.mark.parametrize("status", [429, 502])
async def test_errors_preserve_details_and_the_next_request_recovers(
    monkeypatch, status, route, connect, decision_endpoint
):
    monkeypatch.setenv(f"{route[0].upper()}_API_KEY", "env-key")
    send = connect(route, key="env-key", environment=True)
    error = {"error": {"code": "upstream_unavailable", "retryable": True}}
    decision_endpoint.status = status
    decision_endpoint.response = error
    with pytest.raises(httpx.HTTPStatusError) as failure:
        await send()
    assert failure.value.response.status_code == status and failure.value.response.json() == error
    assert failure.value.request.method == "POST"
    assert str(failure.value.request.url) == decision_endpoint.url + route[2]

    decision_endpoint.status = 200
    decision_endpoint.response_body = b'{"answers":'
    with pytest.raises(json.JSONDecodeError) as invalid:
        await send()
    assert invalid.value.doc == '{"answers":' and invalid.value.pos == len(invalid.value.doc)

    decision_endpoint.response_body = None
    decision_endpoint.response = decision_response(route[0])
    restricted = dict(CONTEXT, policy={"name": "restricted", "allowed": ["allow"]})
    with pytest.raises(ValidationError, match="review is forbidden by restricted") as rejected:
        await send(restricted)
    (err,) = rejected.value.errors(include_url=False)
    assert (err["loc"], err["type"], err["input"]) == (("action",), "value_error", "review")
    assert decision_endpoint.response == decision_response(route[0])
    assert (await send()).action == "review"
    assert restricted["policy"]["allowed"] == ["allow"]


async def test_validation_uses_the_policy_sent_with_the_request(route, decision_endpoint, http_client, asynchronous):
    context = deepcopy(CONTEXT)
    provider, model, path = route
    decision_endpoint.response = decision_response(provider)

    def mutate_after_send(_response):
        context["policy"]["allowed"].clear()

    async def async_mutate(response):
        mutate_after_send(response)

    http_client.event_hooks["response"].append(async_mutate if asynchronous else mutate_after_send)
    client = instructor.from_provider(
        f"{provider}/{model}",
        mode=instructor.Mode.DECISIONS,
        api_key="offline",
        async_client=asynchronous,
        endpoint=decision_endpoint.url + path,
        http_client=http_client,
    )
    result = await resolve(client.create(response_model=Decision, context=context), asynchronous)
    assert decision_endpoint.calls[0]["body"] == request_body(provider, model, CONTEXT)
    assert result.action == "review" and context["policy"]["allowed"] == []
