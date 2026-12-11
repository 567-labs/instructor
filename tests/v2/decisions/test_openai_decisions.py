from __future__ import annotations

import json
from contextlib import AsyncExitStack
from copy import deepcopy
from typing import Annotated, Any, Literal
from unittest.mock import Mock

import httpx
import openai
import pytest
from pydantic import BaseModel, Field

import instructor
from instructor.decisions import Choice, Noul, Question, Score
from tests.coverage._streams import resolve
from tests.openai_http import connected
from tests.v2.decisions._routes import OPENAI, OPENROUTER, TYPESAFE


class Decision(BaseModel):
    action: Literal["allow", "review"] = Field(description="Apply {{ policy | default('the policy') }}")
    probability: Annotated[float, Noul(instructions="Is this unsafe?", when_true="Unsafe", when_false="Safe")]
    severity: Annotated[float, Score(instructions="How severe?", levels=["Low", "Medium", "High"], scale=(0, 10))]


def completion() -> dict:
    return {
        "model": "gpt-6-luna",
        "answers": [
            {
                "name": "action",
                "type": "choice",
                "choice": "review",
                "confidence": 0.9,
                "probabilities": [{"value": "review", "probability": 0.9}],
            },
            {"name": "probability", "type": "predicate", "probability": 0.8},
            {"name": "severity", "type": "score", "score": 1.4, "confidence": 0.7},
        ],
        "usage": {"input_tokens": 12, "total_tokens": 12},
    }


def test_supplied_sdk_prefers_decisions_resource_and_keeps_raw_fields(monkeypatch):
    raw = {**completion(), "provider_metadata": {"version": 3}}
    resource = Mock()
    resource.with_raw_response.create.return_value.http_response = httpx.Response(200, json=raw)
    monkeypatch.setattr(openai.OpenAI, "decisions", resource, raising=False)
    with openai.OpenAI(api_key="local-contract-key", http_client=openai.DefaultHttpxClient(trust_env=False)) as sdk:
        with instructor.from_openai(sdk, mode=instructor.Mode.DECISIONS) as client:
            result, returned = client.create_with_completion(response_model=Decision, input="Evaluate this ticket.")
        assert not sdk.is_closed()
    assert result.severity == 7.0 and returned == raw
    request = resource.with_raw_response.create.call_args.kwargs
    assert request["input"] == "Evaluate this ticket."
    assert request["questions"][0]["instructions"] == "Apply the policy"
    assert [q["type"] for q in request["questions"]] == ["choice", "predicate", "score"]


@pytest.mark.parametrize("older_sdk", [False, True])
def test_supplied_sdk_preserves_caller_settings_and_does_not_retry(decision_endpoint, older_sdk, monkeypatch):
    if older_sdk:
        monkeypatch.setattr(openai.OpenAI, "decisions", None, raising=False)
    decision_endpoint.status = 503
    with openai.OpenAI(
        api_key="local-contract-key",
        base_url=decision_endpoint.url + "/v1",
        http_client=openai.DefaultHttpxClient(trust_env=False),
        max_retries=2,
    ) as sdk:
        timeout = sdk.timeout
        with instructor.from_openai(sdk, mode=instructor.Mode.DECISIONS, timeout=5.0) as client:
            with pytest.raises(openai.APIStatusError):
                client.create(response_model=Decision, input="Evaluate this ticket.")
        assert sdk.max_retries == 2 and sdk.timeout == timeout
        assert not sdk.is_closed()
    assert len(decision_endpoint.calls) == 1


@pytest.mark.parametrize("route", [TYPESAFE, OPENROUTER], ids=lambda r: r.provider)
async def test_jev_rejects_openai_input_before_sending(decision_endpoint, route, http_client, asynchronous):
    jev = decision_endpoint.connect(route, http_client)
    for options, error in (
        ({"input": "Evaluate this ticket."}, "only for OpenAI"),
        ({"safety_identifier": "test"}, "only for OpenAI"),
        ({"prompt_cache_key": "test"}, "only for OpenAI"),
        ({"other": True}, "unexpected keyword"),
        ({}, "context must be a dictionary"),
    ):
        with pytest.raises(TypeError, match=error):
            await resolve(jev.create(response_model=Decision, **options), asynchronous)
    assert decision_endpoint.calls == []


PARTS = [
    {"type": "input_json", "data": {"ticket": "duplicate charge"}},
    {"type": "input_image", "image_url": "https://example.test/policy.png"},
]


@pytest.fixture(params=["provider", "sdk"])
async def client(request, decision_endpoint, http_client, asynchronous):
    async with AsyncExitStack() as stack:
        if request.param == "sdk":
            sdk = await stack.enter_async_context(connected(decision_endpoint.url + "/v1", asynchronous))
            wrapped = instructor.from_openai(sdk, mode=instructor.Mode.DECISIONS)
        else:
            wrapped = decision_endpoint.connect(OPENAI, http_client)
        if isinstance(wrapped, instructor.AsyncDecisionsClient):
            async with wrapped:
                yield wrapped
        else:
            with wrapped:
                yield wrapped
        assert not (sdk.is_closed() if request.param == "sdk" else http_client.is_closed)


@pytest.mark.parametrize("native_input", [None, [{"role": "user", "content": PARTS}]], ids=["context", "parts"])
async def test_openai_decisions_round_trip(decision_endpoint, asynchronous, client, native_input):
    raw = completion()
    decision_endpoint.response = deepcopy(raw)
    context = {"policy": "moderation", "text": "A disputed comment"}
    original = deepcopy(context)
    options: dict[str, Any] = (
        dict(
            prompt_cache_key="test",
            prompt_cache_options={"mode": "explicit", "ttl": "30m"},
            safety_identifier="test-id",
        )
        if native_input
        else {}
    )
    reply = client.create_with_completion(response_model=Decision, context=context, input=native_input, **options)
    result, returned = await resolve(reply, asynchronous)
    assert result.model_dump() == {"action": "review", "probability": 0.8, "severity": 7.0}
    assert returned == raw
    assert context == original
    questions = [
        {
            "name": "action",
            "type": "choice",
            "instructions": "Apply moderation",
            "choices": [{"value": "allow"}, {"value": "review"}],
        },
        {
            "name": "probability",
            "type": "predicate",
            "instructions": 'Is this unsafe?\nCriteria: {"true": "Unsafe", "false": "Safe"}',
        },
        {
            "name": "severity",
            "type": "score",
            "instructions": "How severe?",
            "levels": [{"label": str(i), "description": value} for i, value in enumerate(["Low", "Medium", "High"])],
        },
    ]
    evidence = json.dumps(context, ensure_ascii=False) if native_input is None else native_input
    assert decision_endpoint.calls == [OPENAI.request({**options, "input": evidence, "questions": questions})]


@pytest.mark.parametrize(
    ("index", "patch", "error"),
    [
        (None, {}, "answers array"),
        (None, [], "answer count"),
        (0, None, "answer name"),
        (0, {"name": "other"}, "answer name"),
        (0, {"type": "score"}, "answer type"),
        (0, {"type": "refusal"}, "refused"),
        (0, {"choice": "unknown"}, "invalid choice"),
        (1, {"probability": 1.1}, "invalid noul"),
        (2, {"score": 3}, "invalid score"),
    ],
)
async def test_openai_invalid_answers_fail(decision_endpoint, asynchronous, client, index, patch, error):
    raw = completion()
    if index is None:
        raw["answers"] = patch
    else:
        entry = raw["answers"][index]
        raw["answers"][index] = None if patch is None else entry | patch
    decision_endpoint.response = raw
    with pytest.raises(ValueError, match=error):
        await resolve(client.create(response_model=Decision, context={"policy": "moderation"}), asynchronous)
    assert len(decision_endpoint.calls) == 1


def test_openai_structured_question_metadata_is_preserved():
    from instructor.decisions.openai import request_body
    from instructor.decisions.schema import build_questions

    class Structured(BaseModel):
        action: Annotated[
            Literal["allow", "review"],
            Choice(description={"policy": "review contested cases"}, examples=["dispute"]),
            Question(instructions={"question": "Which action?"}),
        ]
        probability: Annotated[float, Noul(instructions="Is it unsafe?")]

    body = request_body("gpt-6-luna", build_questions(Structured, {}), {})
    choice, predicate = body["questions"]
    assert json.loads(choice["instructions"]) == {"question": "Which action?"}
    assert json.loads(choice["choices"][0]["description"]) == {
        "meaning": {"policy": "review contested cases"},
        "examples": ["dispute"],
    }
    assert predicate == {"name": "probability", "type": "predicate", "instructions": "Is it unsafe?"}
