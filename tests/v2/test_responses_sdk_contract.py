"""Responses wire contracts: real SDKs and loopback HTTP, no provider service."""

import openai
import pytest
from openai.types.responses import Response, ResponseFunctionToolCall
from openai.types.responses.response import IncompleteDetails
from pydantic import BaseModel

import instructor
from instructor import AsyncInstructor, Mode
from instructor.cache import AutoCache
from instructor.core.exceptions import IncompleteOutputException, InstructorRetryException
from tests import openai_http as httpx
from tests._http_server import QuietHandler, serve
from tests._models import turn
from tests.coverage._openai import function_response
from tests.coverage._streams import resolve


class Answer(BaseModel):
    value: int
    label: str = "default-label"


@pytest.fixture
async def request_answer(request, asynchronous):
    calls = []
    status, reason = getattr(request, "param", ("completed", None))
    response = function_response(
        "local-contract",
        "Answer",
        '{"value":42}',
        status=status,
        incomplete_details=IncompleteDetails(reason=reason) if status == "incomplete" else None,
        metadata={"trace": "local-contract"},
    )

    class Handler(QuietHandler):
        def do_POST(self) -> None:
            body = self.read_json()
            calls.append(body)
            assert self.path == "/v1/responses"
            headers = {"x-request-id": "req_local"}
            if body["model"] == "reject":
                error = {"message": "invalid local model", "type": "invalid_request_error", "code": "model_not_found"}
                self.send_json({"error": error}, 400, **headers)
            else:
                self.send_json(response.model_dump(mode="json"), **headers)

    with serve(Handler) as url:
        async with httpx.connected(url + "/v1", asynchronous) as sdk:
            client = instructor.from_openai(sdk, mode=Mode.RESPONSES_TOOLS)
            assert isinstance(client, AsyncInstructor) == asynchronous

            async def create(response_model=Answer, model="local-contract", **kwargs):
                result = client.responses.create(
                    model=model, messages=turn("answer"), response_model=response_model, max_retries=1, **kwargs
                )
                return await resolve(result, asynchronous)

            yield create, calls, reason


@pytest.mark.parametrize("schema", [Answer, None], ids=["typed", "raw"])
async def test_wire_contract(request_answer, schema):
    create, calls, _ = request_answer
    result = await create(schema, max_tokens=100)
    [body] = calls
    assert (body["input"], body["max_output_tokens"]) == (turn("answer"), 100)
    assert body.keys().isdisjoint({"messages", "max_tokens"})
    if schema is None:
        assert isinstance(result, Response)
        assert result.id == "resp_local"
        assert isinstance(result.output[0], ResponseFunctionToolCall)
        assert "tools" not in body
        return
    assert isinstance(result, Answer)
    assert result.value == 42
    assert body["tool_choice"] == {"type": "function", "name": "Answer"}
    assert body["tools"][0]["parameters"]["properties"]["value"]["type"] == "integer"
    assert "function" not in body["tools"][0]


async def test_sdk_error_preserves_request_id_and_code(request_answer):
    create, calls, _ = request_answer
    with pytest.raises(InstructorRetryException) as caught:
        await create(model="reject")
    error = caught.value
    assert error.n_attempts == len(calls) == 1
    cause = error.__cause__
    assert isinstance(cause, openai.BadRequestError)
    assert (cause.status_code, cause.request_id, cause.code) == (400, "req_local", "model_not_found")


def assert_incomplete_response(error: IncompleteOutputException, reason: str | None) -> None:
    response = error.last_completion
    assert isinstance(response, Response)
    assert response.status == "incomplete"
    assert response.incomplete_details is not None
    assert response.incomplete_details.reason == reason
    assert response.metadata == {"trace": "local-contract"}
    assert isinstance(response.output[0], ResponseFunctionToolCall)
    assert response.output[0].arguments == '{"value":42}'
    assert "incomplete" in str(error)
    if reason is not None:
        assert reason in str(error)


@pytest.mark.parametrize(
    "request_answer",
    [("incomplete", "max_output_tokens"), ("incomplete", "content_filter"), ("incomplete", None)],
    indirect=True,
)
async def test_incomplete_responses_are_not_cached(request_answer):
    create, calls, reason = request_answer
    cache = AutoCache()
    for attempt in range(2):
        with pytest.raises(IncompleteOutputException) as caught:
            await create(cache=cache)
        assert_incomplete_response(caught.value, reason)
        assert len(calls) == attempt + 1


async def test_completed_responses_keep_defaults_and_cache(request_answer):
    create, calls, _ = request_answer
    cache = AutoCache()
    for _ in range(2):
        result = await create(cache=cache)
        assert isinstance(result, Answer)
        assert result.model_dump() == {"value": 42, "label": "default-label"}
    assert len(calls) == 1
