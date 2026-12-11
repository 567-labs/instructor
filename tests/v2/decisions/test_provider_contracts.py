from __future__ import annotations

import json
from copy import deepcopy
from itertools import permutations
from typing import Any, Literal

import httpx
import pytest
from pydantic import BaseModel, Field, ValidationError, ValidationInfo, field_validator

from tests.coverage._streams import resolve
from tests.v2.decisions._routes import ROUTES

ACTIONS = ("allow", "review", "block")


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
    "policy": {"name": "moderation", "allowed": list(ACTIONS)},
    "item": {"text": "a disputed comment", "tags": ["public", "discussion"]},
}


def decision_response(provider: str, action: str = "review") -> dict[str, Any]:
    usage: dict[str, Any] = {"input_tokens": 17, "output_tokens": 2}
    if provider == "openrouter":
        usage["cost"] = 0.0042
    metadata = {"provider": provider, "trace": ["opaque", {"attempt": 1}]}
    answer = {"type": "choice", "choice": action, "confidence": 0.8}
    if provider == "openai":
        return {
            "model": "gpt-6-luna",
            "answers": [dict(answer, name="action", probabilities=[{"value": action, "probability": 0.8}])],
            "usage": usage,
            "metadata": metadata,
        }
    return {
        "id": f"{provider}-request",
        "model": f"{provider}-resolved-model",
        "answers": {"action": dict(answer, probabilities={c: 0.8 if c == action else 0.1 for c in ACTIONS})},
        "usage": usage,
        "metadata": metadata,
    }


def expected_request(route, context, key):
    question = {"type": "choice", "instructions": f"Apply {context['policy']['name']} to {context['item']['text']}"}
    if route.provider == "openai":
        body = {
            "input": json.dumps(context, ensure_ascii=False),
            "questions": [dict(question, name="action", choices=[{"value": c} for c in ACTIONS])],
        }
    else:
        body = {"state": context, "questions": {"action": dict(question, criteria=dict.fromkeys(ACTIONS))}}
    return route.request(body, key)


@pytest.fixture
def connect(decision_endpoint, http_client, asynchronous):
    """Check each wire request even when the response is rejected."""

    def bind(route, *, key="explicit", environment=False, **options):
        client = decision_endpoint.connect(route, http_client, None if environment else key, **options)

        async def send(context=None, *, raw=False):
            context = deepcopy(CONTEXT) if context is None else context
            before = deepcopy(context)
            start = len(decision_endpoint.calls)
            call = client.create_with_completion if raw else client.create
            try:
                return await resolve(call(response_model=Decision, context=context), asynchronous)
            finally:
                assert context == before
                assert decision_endpoint.calls[start:] == [expected_request(route, before, key)]

        return send

    return bind


async def test_timeout_overrides_are_local_to_the_request(route, own_sdk, asynchronous):
    context = deepcopy(CONTEXT)
    observed = []

    def reply(request):
        assert request.method == "POST" and str(request.url) == route.url
        assert request.headers["authorization"] == "Bearer local-only"
        assert json.loads(request.content) == expected_request(route, CONTEXT, "local-only")["body"]
        observed.append(dict(request.extensions["timeout"]))
        return httpx.Response(200, json=decision_response(route.provider))

    factory = httpx.AsyncClient if asynchronous else httpx.Client
    borrowed = await own_sdk(factory(timeout=9.0, transport=httpx.MockTransport(reply)))
    original = borrowed.timeout
    default = route.connect(borrowed)
    for client in (default, route.connect(borrowed, timeout=1.75), route.connect(borrowed, timeout=None), default):
        result = await resolve(client.create(response_model=Decision, context=context), asynchronous)
        assert result.action == "review" and context == CONTEXT
        assert borrowed.timeout is original and original == httpx.Timeout(9.0)
    assert observed == [httpx.Timeout(seconds).as_dict() for seconds in (9.0, 1.75, None, 9.0)]


async def test_explicit_and_environment_keys_survive_rotation(monkeypatch, route, connect, decision_endpoint):
    for provider, _, _ in ROUTES:
        monkeypatch.setenv(f"{provider.upper()}_API_KEY", f"{provider}-environment")
    explicit = connect(route)
    env = connect(route, environment=True, key=route.provider + "-environment")
    for provider, _, _ in ROUTES:
        monkeypatch.setenv(f"{provider.upper()}_API_KEY", "rotated")
    decision_endpoint.response = decision_response(route.provider, "allow")
    for send in (explicit, env, explicit):
        assert (await send()).action == "allow"


@pytest.mark.parametrize("order", list(permutations(ROUTES, 2)), ids=lambda pair: "-".join(r.provider for r in pair))
async def test_alternating_clients_isolate_context_auth_and_response(order, connect, decision_endpoint):
    clients = {r: connect(r, key=r.provider) for r in ROUTES}
    schema = Decision.model_json_schema()
    retained = []
    for n, selected in enumerate(order * 2):
        action = ("review", "allow", "block", "review")[n]
        context = deepcopy(CONTEXT)
        context["policy"] = {"name": f"policy-{n}", "allowed": [action]}
        context["item"]["tags"].append(f"request-{n}")
        context["item"]["text"] = f"comment {n}"
        response = decision_response(selected.provider, action)
        response["id"] = f"request-{n}"
        decision_endpoint.response = deepcopy(response)
        result, raw = await clients[selected](context, raw=True)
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
    monkeypatch.setenv(f"{route.provider.upper()}_API_KEY", "env-key")
    send = connect(route, key="env-key", environment=True)
    error = {"error": {"code": "upstream_unavailable", "retryable": True}}
    decision_endpoint.status = status
    decision_endpoint.response = error
    with pytest.raises(httpx.HTTPStatusError) as failure:
        await send()
    assert failure.value.response.status_code == status and failure.value.response.json() == error
    assert failure.value.request.method == "POST"
    assert str(failure.value.request.url) == decision_endpoint.url + route.path

    decision_endpoint.status = 200
    decision_endpoint.response = b'{"answers":'
    with pytest.raises(json.JSONDecodeError) as invalid:
        await send()
    assert invalid.value.doc == '{"answers":' and invalid.value.pos == len(invalid.value.doc)

    decision_endpoint.response = decision_response(route.provider)
    restricted = dict(CONTEXT, policy={"name": "restricted", "allowed": ["allow"]})
    with pytest.raises(ValidationError, match="review is forbidden by restricted") as rejected:
        await send(restricted)
    (err,) = rejected.value.errors(include_url=False)
    assert (err["loc"], err["type"], err["input"]) == (("action",), "value_error", "review")
    assert decision_endpoint.response == decision_response(route.provider)
    assert (await send()).action == "review"
    assert restricted["policy"]["allowed"] == ["allow"]


async def test_validation_uses_the_policy_sent_with_the_request(route, decision_endpoint, http_client, asynchronous):
    context = deepcopy(CONTEXT)
    decision_endpoint.response = decision_response(route.provider)

    def mutate_after_send(_response):
        context["policy"]["allowed"].clear()

    async def async_mutate(response):
        mutate_after_send(response)

    http_client.event_hooks["response"].append(async_mutate if asynchronous else mutate_after_send)
    client = decision_endpoint.connect(route, http_client, "offline")
    result = await resolve(client.create(response_model=Decision, context=context), asynchronous)
    assert decision_endpoint.calls == [expected_request(route, CONTEXT, "offline")]
    assert result.action == "review" and context["policy"]["allowed"] == []
