"""Offline installed-wheel contracts; run outside the repository checkout."""

from __future__ import annotations

import asyncio
import inspect
import json
import sys
from collections.abc import Callable
from functools import partial
from importlib import import_module, metadata, util
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, get_type_hints
from unittest import TestCase

from pydantic import BaseModel, Field
from typing_extensions import get_overloads

import instructor


class Result(BaseModel):
    value: int


def missing_providers() -> None:
    """No SDK is present. Every SDK-backed factory must give an install hint."""
    from instructor.v2.core.errors import ClientError
    from instructor.v2.core.provider_specs import FACTORIES

    sdk_factories = ((name, spec) for name, spec in FACTORIES.items() if spec.sdk_module)
    for name, spec in sdk_factories:
        factory = getattr(instructor, name)
        assert factory is getattr(instructor.v2, name)
        with TestCase().assertRaises((ImportError, ClientError), msg=name) as error:
            factory(object())
        hint = str(error.exception)
        assert f'uv pip install "instructor[{spec.extra}]"' in hint, (name, hint)
        assert not spec.missing_sdk_message or spec.missing_sdk_message in hint, (name, hint)


def _installation(extras: list[str]) -> None:
    from instructor.v2.core.errors import ConfigurationError

    package = Path(instructor.__file__).resolve().parent
    assert package.is_relative_to(Path(sys.prefix).resolve()), package
    assert (package / "py.typed").is_file()
    assert instructor.__version__ == metadata.version("instructor")
    assert metadata.metadata("instructor")["License-Expression"] == "MIT"

    if not any(extras):
        from instructor.v2.core.provider_specs import PROVIDER_SPECS

        declared = metadata.metadata("instructor").get_all("Provides-Extra") or []
        assert {s.extra for s in PROVIDER_SPECS.values() if s.sdk_module} <= set(declared)
        missing_providers()
    profiles = {
        "openai": {"openai"},
        "anthropic": {"anthropic"},
        "cli": {"typer"},
        "google-genai": {"requests"},
        "vertexai": {"requests"},
        "legacy": {"openai", "typer", "jinja2", "requests", "aiohttp", "regex"},
    }
    checked = {"vertexai", "jsonref"}.union(*profiles.values())
    installed = {name for name in checked if util.find_spec(name) is not None}
    expected = {name for extra in extras for name in profiles.get(extra, ())}
    assert installed == expected, (installed, expected)
    providers = {"openai", "anthropic"}
    assert providers & installed == {sdk for sdk in providers if f"from_{sdk}" in instructor.__all__}
    assert ("from_genai" in instructor.__all__) == bool({"vertexai", "google-genai"}.intersection(extras))
    for sdk in providers - installed:
        with TestCase().assertRaisesRegex(ConfigurationError, rf"instructor\[{sdk}\]"):
            instructor.from_provider(f"{sdk}/offline")


def check_exports() -> None:
    exports = {name: getattr(instructor, name) for name in instructor.__all__}
    for path, names in (
        ("v2", ("analyze_schema", "select_mode")),
        ("core.client", ("Instructor", "AsyncInstructor")),
        ("function_calls", ("OpenAISchema", "openai_schema")),
        ("dsl.partial", ("Partial",)),
    ):
        module = import_module(f"instructor.{path}")
        assert all(getattr(module, name) is exports[name] for name in names), path
    assert not {"Instructions", "FinetuneFormat"} & exports.keys()
    assert util.find_spec("instructor.distil") is None


def core(extras: list[str]) -> None:
    _installation(extras)
    check_exports()
    from instructor.v2.dsl.partial import PartialBase

    partial = instructor.Partial[Result]
    assert issubclass(partial, PartialBase)
    snapshots = list(partial.model_from_chunks(['{"value":"', "4", '2"}']))
    assert [item.value for item in snapshots] == ["", "4", 42]
    assert type(snapshots[-1]) is Result

    local = instructor.Instructor(None, lambda **kw: kw["response_model"](value=7))
    assert local.create(Result, []).value == 7
    structured = instructor.patch(
        create=lambda **_kw: {"output": [{"type": "function_call", "name": "Result", "arguments": '{"value":7}'}]},
        mode=instructor.Mode.RESPONSES_TOOLS,
    )
    assert structured(response_model=Result).value == 7
    event = SimpleNamespace(type="response.function_call_arguments.delta", delta='{"value":7}')
    assert list(partial.extract_json([event], instructor.Mode.RESPONSES_TOOLS)) == [event.delta]
    assert "openai" not in sys.modules
    schema = instructor.generate_openai_schema(Result)
    assert schema["parameters"]["required"] == ["value"]
    assert instructor.response_schema(Result).model_validate({"value": 7}).value == 7

    from instructor.v2.core.templating import apply_template
    from instructor.v2.providers.openai.schema import make_strict_schema

    for media in (instructor.Image, instructor.Audio, instructor.PDF):
        assert get_type_hints(media.to_openai)["mode"] is instructor.Mode
    media_adapters = {f"instructor.v2.providers.{p}.multimodal" for p in ("anthropic", "genai", "mistral", "openai")}
    assert media_adapters.isdisjoint(sys.modules)
    assert instructor.PDFWithCacheControl.from_raw_base64("JVBERi0=").to_anthropic()["cache_control"] == {
        "type": "ephemeral"
    }
    assert media_adapters.intersection(sys.modules) == {"instructor.v2.providers.anthropic.multimodal"}
    assert {"google.genai", "openai"}.isdisjoint(sys.modules)

    factories = (getattr(instructor, name) for name in instructor.__all__ if name.startswith("from_"))
    for factory in factories:
        assert all("return" in get_type_hints(impl) for impl in (factory, *get_overloads(factory))), factory
    if "from_genai" in instructor.__all__:
        from google.genai.types import FunctionDeclaration

        assert util.find_spec("google.generativeai") is None
        assert isinstance(instructor.generate_gemini_schema(Result), FunctionDeclaration)
    assert not make_strict_schema(schema["parameters"])["additionalProperties"]
    assert apply_template(" hello", {"k": 1}) == "hello"
    if "legacy" in extras:
        assert apply_template("{{ k }}", {"k": 7}) == "7"
    else:
        with TestCase().assertRaisesRegex(ImportError, r"instructor\[templates\]"):
            apply_template("{{ k }}", {"k": 7})


def mock_transports(sdk: Any, reply: Callable[[str, dict[str, Any]], dict[str, Any]]) -> tuple[partial, partial]:
    # The installed SDK determines whether httpx or httpx2 owns the transport.
    http = import_module(sdk.DefaultHttpxClient.__base__.__module__.split(".")[0])

    def send(request):
        return http.Response(200, json=reply(request.url.path, json.loads(request.content)))

    options = dict(transport=http.MockTransport(send), trust_env=False)
    return partial(http.Client, **options), partial(http.AsyncClient, **options)


async def check_openai() -> None:
    import openai

    class Route(BaseModel):
        team: Literal["billing", "support"] = Field(description="Which team handles this request?")

    endpoint = "https://package-contract.invalid/v1"
    model, prompt = "offline-model", "Return seven."
    ticket = "Refund the duplicate charge."
    messages: list[instructor.Message] = [{"role": "user", "content": prompt}]

    def completion(path: str, body: dict[str, Any]) -> dict[str, Any]:
        match path:
            case "/v1/decisions":
                assert (body["model"], body["input"]) == ("gpt-6-luna", ticket)
                assert body["questions"][0]["name"] == "team"
                return {
                    "model": "gpt-6-luna",
                    "answers": [{"name": "team", "type": "choice", "choice": "billing"}],
                    "usage": {"input_tokens": 8, "output_tokens": 0, "total_tokens": 8},
                }
            case "/v1/responses":
                assert "tools" not in body
                assert body["text"]["format"]["name"] == "Result"
                assert body["text"]["format"]["strict"] is False
                content = [{"type": "output_text", "text": '{"value":"7"}', "annotations": []}]
                message = {"role": "assistant", "content": content, "type": "message"}
                return {"status": "completed", "output": [message]}
            case "/v1/chat/completions":
                assert body["tools"][0]["function"]["name"] == "Result"
                function = {"name": "Result", "arguments": '{"value":7}'}
                tool = {"id": "offline-tool", "type": "function", "function": function}
                message = {"role": "assistant", "tool_calls": [tool]}
                return {
                    "id": "offline-completion",
                    "object": "chat.completion",
                    "created": 1,
                    "model": model,
                    "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
                    "choices": [{"index": 0, "finish_reason": "tool_calls", "message": message}],
                }
        raise AssertionError(path)

    sync_http, async_http = mock_transports(openai, completion)
    with sync_http() as transport:
        with instructor.from_provider(
            "openai/gpt-6-luna",
            mode=instructor.Mode.DECISIONS,
            api_key="local",
            endpoint=endpoint + "/decisions",
            http_client=transport,
        ) as decisions:
            assert decisions.create(response_model=Route, input=ticket).team == "billing"
        assert not transport.is_closed

    with openai.OpenAI(api_key="offline", base_url=endpoint, http_client=sync_http()) as client:
        wrapped = instructor.from_openai(client)
        assert isinstance(wrapped, instructor.Instructor)
        result = wrapped.chat.completions.create(model=model, response_model=Result, messages=messages, max_retries=0)
        answer = wrapped.responses.create(model=model, input=prompt, response_model=Result, strict=False)
        assert isinstance(result, Result)
        assert result.value == answer.value == 7
        with instructor.from_openai(client, mode=instructor.Mode.DECISIONS) as decisions:
            assert decisions.create(response_model=Route, input=ticket).team == "billing"

    async with openai.AsyncOpenAI(api_key="offline", base_url=endpoint, http_client=async_http()) as client:
        wrapped = instructor.from_openai(client)
        assert isinstance(wrapped, instructor.AsyncInstructor)
        result = await wrapped.chat.completions.create(
            model=model, response_model=Result, messages=messages, max_retries=0
        )
        answer = await wrapped.responses.create(model=model, input=prompt, response_model=Result, strict=False)
        assert isinstance(result, Result)
        assert result.value == answer.value == 7
        async with instructor.from_openai(client, mode=instructor.Mode.DECISIONS) as decisions:
            decision = await decisions.create(response_model=Route, input=ticket)
            assert decision.team == "billing"

    assert "anthropic" not in sys.modules


async def check_anthropic() -> None:
    import anthropic

    replies = iter(["bad", 7] * 2)  # One failed validation and one correction on each client.

    def completion(path: str, body: dict[str, Any]) -> dict[str, Any]:
        assert (path, body["tools"][0]["name"]) == ("/v1/messages", "Result")
        return {
            "id": "offline",
            "type": "message",
            "role": "assistant",
            "model": "offline",
            "stop_reason": "tool_use",
            "content": [{"type": "tool_use", "id": "1", "name": "Result", "input": {"value": next(replies)}}],
            "usage": {"input_tokens": 3, "output_tokens": 2},
        }

    kwargs: dict[str, Any] = dict(
        model="offline",
        max_tokens=64,
        response_model=Result,
        messages=[{"role": "user", "content": "Return seven."}],
        context={"trace_id": 1},
        max_retries=1,
    )
    sync_http, async_http = mock_transports(anthropic, completion)
    with anthropic.Anthropic(api_key="offline", http_client=sync_http()) as client:
        result = instructor.from_anthropic(client).create(**kwargs)
        assert (result.value, result._total_usage.input_tokens, result._total_usage.output_tokens) == (7, 6, 4)

    async with anthropic.AsyncAnthropic(api_key="offline", http_client=async_http()) as client:
        result = await instructor.from_anthropic(client).create(**kwargs)
        assert (result.value, result._total_usage.input_tokens, result._total_usage.output_tokens) == (7, 6, 4)
    assert next(replies, None) is None
    assert "openai" not in sys.modules


async def check_native(provider: str) -> None:
    from instructor.v2.core.registry import mode_registry

    endpoint: instructor.RequestOptions = (
        {"api_host": "127.0.0.1:0"} if provider == "xai" else {"base_url": "https://offline.invalid"}
    )
    for asynchronous, wrapper in ((False, instructor.Instructor), (True, instructor.AsyncInstructor)):
        client = instructor.from_provider(
            f"{provider}/offline", api_key="test-key", async_client=asynchronous, **endpoint
        )
        assert isinstance(client, wrapper)
        handlers = mode_registry.get_handlers(client.provider, client.mode)
        model, request = handlers.prepare(Result, {"messages": [{"role": "user", "content": "test"}]}, False)
        assert model
        assert request
        close = getattr(client.client, "close", None) or getattr(client.client, "aclose", None)
        if close and inspect.isawaitable(closing := close()):
            await closing
    assert not {"openai", "anthropic"}.intersection(sys.modules)


if __name__ == "__main__":
    # Run in separate processes, including when both SDKs are installed.
    match sys.argv[1:]:
        case ["core", extras]:
            core(extras.split(","))
        case ["native", provider]:
            asyncio.run(check_native(provider))
        case ["openai"]:
            asyncio.run(check_openai())
        case ["anthropic"]:
            asyncio.run(check_anthropic())
        case _:
            raise ValueError(sys.argv[1:])
    assert "instructor.v2.validation.async_validators" not in sys.modules
    from instructor.v2.core.response_model import prepare_response_model
    from instructor.v2.validation import async_field_validator

    class Late(Result):
        @async_field_validator("value")
        async def validate_later(cls, value: int) -> int:
            return value

    with TestCase().assertRaisesRegex(ValueError, r"Late\.validate_later"):
        prepare_response_model(list[Late])
    print(f"Installed-wheel {sys.argv[1:]} passed on Python {sys.version.split()[0]}")
