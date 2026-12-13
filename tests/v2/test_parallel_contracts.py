from __future__ import annotations

from collections import deque
from collections.abc import Generator, Iterable
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, contextmanager, nullcontext
from datetime import date
from functools import partial
from typing import Any, cast

import pytest
from hypothesis import given, settings, strategies as st
from pydantic import BaseModel, ConfigDict, ValidationError, ValidationInfo, field_validator

import instructor
from instructor import Mode, Provider
from instructor.v2.core.errors import InstructorRetryException, ResponseParsingError
from instructor.v2.core.registry import mode_registry
from instructor.v2.core.retry import retry_async_v2, retry_sync_v2
from instructor.v2.dsl.parallel import VertexAIParallelModel
from tests._http_server import QuietHandler, serve
from tests._models import turn
from tests.coverage._openai import chat_completion
from tests.coverage._streams import resolve
from tests.v2._answers import PARALLEL_CASES, sdk_response


class Contract(BaseModel):
    model_config = ConfigDict(title="extract_contract")
    value: bool

    @field_validator("value")
    @classmethod
    def apply_context(cls, value: bool, info: ValidationInfo) -> bool:
        return value != bool((info.context or {}).get("invert"))


class ExtraTitle(Contract):
    model_config = ConfigDict(json_schema_extra={"title": "extra_contract"})


CASES = [*PARALLEL_CASES, (Provider.VERTEXAI, Mode.PARALLEL_TOOLS)]


class Untitled(Contract):
    @classmethod
    def model_json_schema(cls, *args, **kwargs):
        schema = super().model_json_schema(*args, **kwargs)
        del schema["title"]
        return schema


def parse(provider, mode, response, model=Contract, strict=True):
    target = cast(Any, Iterable)[model]
    if provider is Provider.VERTEXAI:
        target = cast(Any, VertexAIParallelModel(target))
    return mode_registry.get_handlers(provider, mode).response_parser(response, target, {"invert": True}, strict)


class Event(BaseModel):
    value: date


@pytest.mark.parametrize("provider", [Provider.GENAI, Provider.ANTHROPIC, Provider.BEDROCK])
@given(st.dates())
def test_decoded_tool_arguments_keep_strict_json_semantics(provider, day):
    reply = sdk_response(provider, [("Event", day.isoformat())])
    parse_one = mode_registry.get_handlers(provider, Mode.TOOLS).response_parser
    assert parse_one(reply, Event, strict=True).value == day


@pytest.mark.parametrize("provider,mode", CASES)
@pytest.mark.parametrize("model", [Contract, ExtraTitle, Untitled])
def test_declared_name_context_and_strict_validation(provider, mode, model):
    name = model.__name__ if provider is Provider.VERTEXAI else model.model_json_schema().get("title", model.__name__)
    for value, strict in ((True, True), ("true", False)):
        (result,) = parse(provider, mode, sdk_response(provider, [(name, value)]), model, strict)
        assert result.value is False
    with pytest.raises(ValidationError):
        parse(provider, mode, sdk_response(provider, [(name, True), (name, "true")]), model)
    _, request = mode_registry.get_handlers(provider, mode).request_handler(cast(Any, Iterable)[model], {})
    if provider is Provider.VERTEXAI:
        (tool,) = request["config"].tools
        assert [f.name for f in tool.function_declarations] == [name]
        return
    (tool,) = request.get("tools", request.get("_xai_tools"))
    assert tool.get("function", tool)["name"] == name


@pytest.mark.parametrize("provider,mode", CASES)
@given(values=st.lists(st.booleans(), min_size=1, max_size=5), position=st.integers(0, 5))
@settings(max_examples=16)
def test_unknown_call_rejected_before_any_item_escapes(provider, mode, values, position):
    """01469b69, dd382f5f. Unknown names fail the whole attempt, even after valid calls."""
    name = "Contract" if provider is Provider.VERTEXAI else "extract_contract"
    calls = [(name, value) for value in values]
    calls.insert(position, ("Unknown", True))
    response = sdk_response(provider, calls)
    with pytest.raises(ResponseParsingError, match="Unknown") as exc:
        parse(provider, mode, response)
    assert exc.value.raw_response is response
    assert name in str(exc.value)


@given(st.text(max_size=32))
def test_missing_choices_or_calls_are_retryable(content):
    """9bcef984. A successful text response alone is never a successful parallel tool call."""
    raw = chat_completion(content=content)
    for response, problem in ((raw, "No tool calls"), (raw.model_copy(update={"choices": []}), "No choices")):
        with pytest.raises(ResponseParsingError, match=problem) as exc:
            parse(Provider.OPENAI, Mode.TOOLS, response)
        assert exc.value.raw_response is response


def http_service(requests, replies) -> AbstractContextManager[str]:
    class Handler(QuietHandler):
        def do_POST(self):
            body = self.read_json()
            names = [tool.get("function", tool)["name"] for tool in body["tools"]]
            requests.append((names, len(body["messages"])))
            self.send_json(replies.popleft())

    return serve(Handler)


@contextmanager
def xai_service(requests, replies) -> Generator[str, None, None]:
    grpc = pytest.importorskip("grpc")
    service = pytest.importorskip("xai_sdk.proto").chat_pb2_grpc

    class Handler(service.ChatServicer):
        def GetCompletion(self, request, _context):
            requests.append(([t.function.name for t in request.tools], len(request.messages)))
            return replies.popleft()

    with ThreadPoolExecutor(max_workers=2) as pool:
        server = grpc.server(pool)
        service.add_ChatServicer_to_server(Handler(), server)
        port = server.add_secure_port("127.0.0.1:0", grpc.local_server_credentials())
        server.start()
        try:
            yield f"localhost:{port}"
        finally:
            server.stop(0).wait()


async def bind(own_sdk, provider: Provider, mode: Mode, url: str, asynchronous: bool) -> instructor.Instructor[Any]:
    if provider is Provider.MISTRAL:
        import httpx

        from instructor.v2.providers.mistral.client import Mistral

        client = await own_sdk(httpx.Client(trust_env=False))
        async_client = await own_sdk(httpx.AsyncClient(trust_env=False))
        sdk = Mistral(api_key="local-only", server_url=url, client=client, async_client=async_client)
        return instructor.from_mistral(sdk, mode, use_async=asynchronous)

    options: dict[str, Any] = (
        dict(api_host=url, timeout=5) if provider is Provider.XAI else dict(base_url=url, max_retries=0)
    )
    wrapped = instructor.from_provider(
        f"{provider.value}/local-model", asynchronous, api_key="local-only", mode=mode, **options
    )
    assert isinstance(wrapped, instructor.Instructor)
    await own_sdk(wrapped.client)
    return wrapped


KNOWN = [("extract_contract", True)]
UNKNOWN = [*KNOWN, ("Unknown", True)]


@pytest.mark.parametrize("provider,mode", PARALLEL_CASES)
@pytest.mark.parametrize(
    "attempts,expected",
    [
        pytest.param((UNKNOWN, KNOWN), nullcontext(), id="unknown"),
        pytest.param((UNKNOWN, UNKNOWN), pytest.raises(InstructorRetryException), id="exhaust"),
        pytest.param(([], KNOWN), nullcontext(), id="empty"),
    ],
)
async def test_parallel_retries_through_real_sdks(provider, mode, asynchronous, attempts, expected, own_sdk):
    replies = deque(sdk_response(provider, calls, wire=True) for calls in attempts)
    requests = []
    native = provider is Provider.XAI
    serve_local = xai_service if native else http_service
    retry = retry_async_v2 if asynchronous else retry_sync_v2
    with serve_local(requests, replies) as url:
        wrapped = await bind(own_sdk, provider, mode, url, asynchronous)
        options = dict(messages=turn("Extract"), model="local-model", max_tokens=64)
        context = {"invert": True}
        target = Iterable[Contract]
        if mode is Mode.TOOLS:
            # Legacy TOOLS dispatches multiple calls through the raw endpoint, without a tasks envelope.
            model, request = mode_registry.get_handlers(provider, mode).request_handler(cast(Any, target), options)
            endpoint = partial(wrapped.create, response_model=None)
            call = partial(retry, endpoint, model, provider, mode, context, 1, (), request, True)
        else:
            call = partial(
                wrapped.create, response_model=target, context=context, strict=True, max_retries=1, **options
            )
        with expected as exc:
            (item,) = await resolve(call(), asynchronous)
            assert item.model_dump() == {"value": False}
            if native:
                assert item._raw_response.id == "local"
                assert [c.function.name for c in item._raw_response.tool_calls] == ["extract_contract"]
    if exc is not None:
        failures = exc.value.failed_attempts
        assert failures is not None
        assert len(failures) == 2
        assert all(isinstance(f.exception, ResponseParsingError) for f in failures)
    (names, initial), (retry_names, corrected) = requests
    assert not replies
    assert names == retry_names == ["extract_contract"]
    assert corrected > initial
