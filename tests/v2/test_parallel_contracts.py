from __future__ import annotations

from collections import deque
from collections.abc import Generator, Iterable
from concurrent.futures import ThreadPoolExecutor
from contextlib import AsyncExitStack, contextmanager
from datetime import date
from typing import Any, cast

import pytest
from hypothesis import given, settings, strategies as st
from pydantic import BaseModel, ConfigDict, ValidationError, ValidationInfo, field_validator

import instructor
from instructor import Mode
from instructor.v2.core.errors import InstructorRetryException, ResponseParsingError
from instructor.v2.core.providers import Provider
from instructor.v2.core.registry import mode_registry
from instructor.v2.core.retry import retry_async_v2, retry_sync_v2
from instructor.v2.dsl.parallel import VertexAIParallelModel
from tests._http_server import QuietHandler, serve
from tests.coverage._openai import chat_completion, tool_call
from tests.coverage._streams import resolve
from tests.coverage._xai import xai_event


class Contract(BaseModel):
    model_config = ConfigDict(title="extract_contract")
    value: bool

    @field_validator("value")
    @classmethod
    def apply_context(cls, value: bool, info: ValidationInfo) -> bool:
        return not value if (info.context or {}).get("invert") else value


class ExtraTitle(Contract):
    model_config = ConfigDict(json_schema_extra={"title": "extra_contract"})


CASES = [
    (Provider.OPENAI, Mode.TOOLS),
    (Provider.OPENAI, Mode.PARALLEL_TOOLS),
    (Provider.ANTHROPIC, Mode.TOOLS),
    (Provider.ANTHROPIC, Mode.PARALLEL_TOOLS),
    (Provider.MISTRAL, Mode.TOOLS),
    (Provider.XAI, Mode.PARALLEL_TOOLS),
    (Provider.VERTEXAI, Mode.PARALLEL_TOOLS),
]


class Untitled(Contract):
    @classmethod
    def model_json_schema(cls, *args, **kwargs):
        schema = super().model_json_schema(*args, **kwargs)
        del schema["title"]
        return schema


def sdk_response(provider: Provider, calls: list[tuple[str, Any]], *, wire: bool = False) -> Any:
    if provider is Provider.VERTEXAI:
        gm = pytest.importorskip("google.genai.types")
        parts = [{"function_call": {"name": name, "args": {"value": v}}} for name, v in calls]
        return gm.GenerateContentResponse.model_validate(
            {"candidates": [{"content": {"role": "model", "parts": parts}}]}
        )
    if provider is Provider.ANTHROPIC:
        from tests.coverage._anthropic import message, tool

        blocks = [tool(name, {"value": v}, f"call_{i}") for i, (name, v) in enumerate(calls)]
        result = message(*blocks, stop_reason="tool_use")
        return result.model_dump(mode="json") if wire else result
    tools = [tool_call(name, {"value": v}, f"call_{i}") for i, (name, v) in enumerate(calls)]
    if provider is Provider.XAI:
        return xai_event(wire=wire, tool_calls=[{"id": t.id, "function": t.function.model_dump()} for t in tools])
    response = chat_completion(tool_calls=tools, usage=True)
    if wire:
        return response.model_dump(mode="json")
    if provider is Provider.MISTRAL:
        from tests.coverage._mistral import models

        return models.ChatCompletionResponse.model_validate(response.model_dump())
    return response


def parse(provider, mode, response, model=Contract, strict=True):
    target = cast(Any, Iterable)[model]
    if provider is Provider.VERTEXAI:
        target = cast(Any, VertexAIParallelModel(target))
    return mode_registry.get_handlers(provider, mode).response_parser(response, target, {"invert": True}, strict)


class Event(BaseModel):
    value: date


@given(st.dates())
def test_decoded_tool_arguments_keep_strict_json_semantics(day):
    from tests.coverage._bedrock import tool_response

    calls = [("Event", day.isoformat())]
    for provider, response in (
        (Provider.GENAI, sdk_response(Provider.VERTEXAI, calls)),
        (Provider.ANTHROPIC, sdk_response(Provider.ANTHROPIC, calls)),
        (Provider.BEDROCK, tool_response({"value": day.isoformat()}, "Event")),
    ):
        parse_one = mode_registry.get_handlers(provider, Mode.TOOLS).response_parser
        assert parse_one(response, Event, strict=True).value == day


@pytest.mark.parametrize("provider,mode", CASES)
@pytest.mark.parametrize("model", [Contract, ExtraTitle, Untitled])
def test_declared_name_context_and_strict_validation(provider, mode, model):
    name = model.__name__ if provider is Provider.VERTEXAI else model.model_json_schema().get("title", model.__name__)
    for value, strict in ((True, True), ("true", False)):
        (result,) = parse(provider, mode, sdk_response(provider, [(name, value)]), model, strict)
        assert result.value is False
    with pytest.raises(ValidationError):
        parse(provider, mode, sdk_response(provider, [(name, True), (name, "true")]), model)
    if provider is not Provider.VERTEXAI:
        _, request = mode_registry.get_handlers(provider, mode).request_handler(cast(Any, Iterable)[model], {})
        (tool,) = request.get("tools") or request["_xai_tools"]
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
    assert exc.value.raw_response is response and name in str(exc.value)


@given(st.text(max_size=32))
def test_missing_choices_or_calls_are_retryable(content):
    """9bcef984. A successful text response alone is never a successful parallel tool call."""
    raw = chat_completion(content=content)
    for response, problem in ((raw, "No tool calls"), (raw.model_copy(update={"choices": []}), "No choices")):
        with pytest.raises(ResponseParsingError, match=problem) as exc:
            parse(Provider.OPENAI, Mode.TOOLS, response)
        assert exc.value.raw_response is response


@contextmanager
def http_service(requests, replies) -> Generator[str, None, None]:
    class Handler(QuietHandler):
        def do_POST(self):
            requests.append(self.read_json())
            self.send_json(replies.popleft())

    with serve(Handler) as url:
        yield url


@contextmanager
def xai_service(requests, replies) -> Generator[str, None, None]:
    grpc = pytest.importorskip("grpc")
    service = pytest.importorskip("xai_sdk.proto").chat_pb2_grpc

    class Handler(service.ChatServicer):
        def GetCompletion(self, request, _context):
            requests.append(request)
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


async def bind(stack: AsyncExitStack, provider: Provider, mode: Mode, url: str, asynchronous: bool) -> tuple[Any, Any]:
    if provider is Provider.XAI:
        module = pytest.importorskip("xai_sdk.aio.client" if asynchronous else "xai_sdk.sync.client")
        return instructor.from_xai(module.Client(api_key="local-only", api_host=url, timeout=5), mode), None
    if provider is Provider.MISTRAL:
        import httpx

        from instructor.v2.providers.mistral.client import Mistral

        client = stack.enter_context(httpx.Client(trust_env=False))
        async_client = await stack.enter_async_context(httpx.AsyncClient(trust_env=False))
        sdk = Mistral(api_key="local-only", server_url=url, client=client, async_client=async_client)
        return instructor.from_mistral(
            sdk, mode, use_async=asynchronous
        ), sdk.chat.complete_async if asynchronous else sdk.chat.complete

    sdk_module = pytest.importorskip(provider.value)
    name = "OpenAI" if provider is Provider.OPENAI else "Anthropic"
    cls = getattr(sdk_module, "Async" + name if asynchronous else name)
    sdk = cls(api_key="local-only", base_url=url, max_retries=0)
    if asynchronous:
        await stack.enter_async_context(sdk)
    else:
        stack.enter_context(sdk)
    if provider is Provider.OPENAI:
        return instructor.from_openai(sdk, mode), sdk.chat.completions.create
    return instructor.from_anthropic(sdk, mode), sdk.messages.create


@pytest.mark.parametrize("provider,mode", [c for c in CASES if c[0] is not Provider.VERTEXAI])
@pytest.mark.parametrize("fault", ["unknown", "exhaust", "empty"])
async def test_parallel_retries_through_real_sdks(provider, mode, asynchronous, fault):
    good = [("extract_contract", True)]
    exhaust = fault == "exhaust"
    bad = sdk_response(provider, [] if fault == "empty" else [*good, ("Unknown", True)], wire=True)
    replies = deque([bad, bad if exhaust else sdk_response(provider, good, wire=True)])
    requests = []
    serve_local = xai_service if provider is Provider.XAI else http_service
    async with AsyncExitStack() as stack:
        url = stack.enter_context(serve_local(requests, replies))
        wrapped, endpoint = await bind(stack, provider, mode, url, asynchronous)
        options = dict(messages=[{"role": "user", "content": "Extract"}], model="local-model", max_tokens=64)
        context = {"invert": True}

        async def call():
            if mode is Mode.PARALLEL_TOOLS:
                result = wrapped.create(
                    response_model=Iterable[Contract], context=context, strict=True, max_retries=1, **options
                )
            else:
                # Public TOOLS wraps Iterable in a tasks field. Direct handlers support multiple tool calls.
                prepare = mode_registry.get_handlers(provider, mode).request_handler
                model, request = prepare(cast(Any, Iterable[Contract]), options)
                retry = retry_async_v2 if asynchronous else retry_sync_v2
                result = retry(endpoint, model, provider, mode, context, 1, (), request, True)
            return await resolve(result, asynchronous)

        if exhaust:
            with pytest.raises(InstructorRetryException) as exc:
                await call()
            failures = exc.value.failed_attempts
            assert (
                failures and len(failures) == 2 and all(isinstance(f.exception, ResponseParsingError) for f in failures)
            )
        else:
            items = list(await call())
            assert len(items) == 1
            item = items[0]
            assert item.model_dump() == {"value": False}
            if provider is Provider.XAI:
                assert item._raw_response.id == "local"
                assert [c.function.name for c in item._raw_response.tool_calls] == ["extract_contract"]
    first, second = requests
    assert not replies
    if provider is Provider.XAI:
        assert [t.function.name for t in first.tools] == ["extract_contract"]
        assert len(second.messages) > len(first.messages)
    else:
        (tool,) = first["tools"]
        assert tool.get("function", tool)["name"] == "extract_contract"
        assert len(second["messages"]) > len(first["messages"])
