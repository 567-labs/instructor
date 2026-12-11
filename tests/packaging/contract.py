"""Offline installed-wheel contracts; run outside the repository checkout."""

from __future__ import annotations

import asyncio
import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import sys
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

import instructor


class Result(BaseModel):
    value: int


def missing_providers() -> None:
    """No SDK is present. Every SDK-backed factory must give an install hint."""
    from instructor.v2.core.errors import ClientError
    from instructor.v2.core.provider_specs import FACTORIES

    for name, spec in FACTORIES.items():
        if spec.sdk_module is None:
            continue  # LiteLLM accepts a plain callable.
        factory = getattr(instructor.v2, name)
        try:
            factory(object())
        except (ImportError, ClientError) as exc:
            assert f"instructor[{spec.extra}]" in str(exc), (name, exc)
            if spec.missing_sdk_message:
                assert spec.missing_sdk_message in str(exc), (name, exc)
        else:
            raise AssertionError(f"{name} accepted a client without its SDK")


def _installation(extras: list[str]) -> None:
    package = Path(instructor.__file__).resolve().parent
    assert package.is_relative_to(Path(sys.prefix).resolve()), package
    assert (package / "py.typed").is_file()
    assert instructor.__version__ == importlib.metadata.version("instructor")
    assert importlib.metadata.metadata("instructor")["License-Expression"] == "MIT"

    if not any(extras):
        missing_providers()
    legacy = "legacy" in extras
    google = bool({"vertexai", "google-genai"}.intersection(extras))
    for sdk, installed in (
        ("openai", legacy or "openai" in extras),
        ("anthropic", "anthropic" in extras),
        ("typer", legacy or "cli" in extras),
        ("jinja2", legacy),
        ("requests", legacy or google),
        ("aiohttp", legacy),
        ("vertexai", False),
        ("jsonref", False),
        ("regex", legacy),
    ):
        assert (importlib.util.find_spec(sdk) is not None) == installed, sdk
    for sdk in ("openai", "anthropic"):
        exposed = f"from_{sdk}" in instructor.__all__
        assert exposed == (importlib.util.find_spec(sdk) is not None)
        if not exposed:
            from instructor.v2.core.errors import ConfigurationError

            try:
                instructor.from_provider(f"{sdk}/offline")
            except ConfigurationError as exc:
                assert f"instructor[{sdk}]" in str(exc)
            else:
                raise AssertionError(f"{sdk} should require an SDK")
    assert ("from_genai" in instructor.__all__) == google


def core(extras: list[str]) -> None:
    _installation(extras)
    assert instructor.v2.analyze_schema is instructor.analyze_schema
    assert instructor.v2.select_mode is instructor.select_mode
    for name in instructor.__all__:
        getattr(instructor, name)
    for module, name in (
        ("instructor.core.client", "Instructor"),
        ("instructor.core.client", "AsyncInstructor"),
        ("instructor.function_calls", "OpenAISchema"),
        ("instructor.function_calls", "openai_schema"),
        ("instructor.dsl.partial", "Partial"),
    ):
        assert getattr(importlib.import_module(module), name) is getattr(instructor, name)

    from instructor.v2.dsl.partial import PartialBase

    partial = instructor.Partial[Result]
    assert issubclass(partial, PartialBase)
    snapshots = list(partial.model_from_chunks(['{"value":"', "4", '2"}']))
    assert [item.value for item in snapshots] == ["", "4", 42]
    assert type(snapshots[-1]) is Result

    assert not {"Instructions", "FinetuneFormat"} & set(instructor.__all__)
    assert importlib.util.find_spec("instructor.distil") is None
    local = instructor.Instructor(None, lambda **kw: kw["response_model"](value=7))
    assert local.create(Result, []).value == 7
    assert "openai" not in sys.modules
    schema = instructor.generate_openai_schema(Result)
    assert schema["parameters"]["required"] == ["value"]
    assert instructor.response_schema(Result).model_validate({"value": 7}).value == 7

    from typing import get_type_hints

    from typing_extensions import get_overloads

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
    assert "google.genai" not in sys.modules and "openai" not in sys.modules

    factories = [
        instructor.from_provider,
        *(
            getattr(instructor, "from_" + name)
            for name in ("openai", "anthropic", "genai")
            if "from_" + name in instructor.__all__
        ),
    ]
    for factory in factories:
        for implementation in (factory, *get_overloads(factory)):
            assert "return" in get_type_hints(implementation)
    if "from_genai" in instructor.__all__:
        from google.genai.types import FunctionDeclaration

        assert importlib.util.find_spec("google.generativeai") is None
        assert isinstance(instructor.generate_gemini_schema(Result), FunctionDeclaration)
    assert not make_strict_schema(schema["parameters"])["additionalProperties"]
    assert apply_template(" hello", {"k": 1}) == "hello"
    if "legacy" in extras:
        assert apply_template("{{ k }}", {"k": 7}) == "7"
    else:
        try:
            apply_template("{{ k }}", {"k": 7})
        except ImportError as exc:
            assert "instructor[templates]" in str(exc)
        else:
            raise AssertionError("Jinja should be optional")


def check_openai() -> None:
    import openai

    class Route(BaseModel):
        team: Literal["billing", "support"] = Field(description="Which team handles this request?")

    sdk_major = int(importlib.metadata.version("openai").split(".", 1)[0])
    http = importlib.import_module("httpx2" if sdk_major >= 3 else "httpx")
    endpoint = "https://package-contract.invalid/v1"

    def completion(request: Any) -> Any:
        body = json.loads(request.content)
        if request.url.path == "/v1/decisions":
            assert body["model"] == "gpt-6-luna" and body["input"] == "Refund the duplicate charge."
            assert body["questions"][0]["name"] == "team"
            return http.Response(
                200,
                json={
                    "model": "gpt-6-luna",
                    "answers": [{"name": "team", "type": "choice", "choice": "billing"}],
                    "usage": {"input_tokens": 8, "output_tokens": 0, "total_tokens": 8},
                },
            )
        if request.url.path == "/v1/responses":
            assert body["text"]["format"]["name"] == "Result" and "tools" not in body
            assert body["text"]["format"]["strict"] is False
            content = [{"type": "output_text", "text": '{"value":"7"}', "annotations": []}]
            return http.Response(
                200,
                json={"status": "completed", "output": [{"type": "message", "role": "assistant", "content": content}]},
            )
        assert request.url.path == "/v1/chat/completions"
        assert body["tools"][0]["function"]["name"] == "Result"
        return http.Response(
            200,
            json={
                "id": "offline-completion",
                "object": "chat.completion",
                "created": 1,
                "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
                "model": "offline-model",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "offline-tool",
                                    "type": "function",
                                    "function": {"name": "Result", "arguments": '{"value":7}'},
                                }
                            ],
                        },
                    }
                ],
            },
        )

    with http.Client(transport=http.MockTransport(completion), trust_env=False) as transport:
        with instructor.from_provider(
            "openai/gpt-6-luna",
            mode=instructor.Mode.DECISIONS,
            api_key="local",
            endpoint=endpoint + "/decisions",
            http_client=transport,
        ) as decisions:
            assert decisions.create(response_model=Route, input="Refund the duplicate charge.").team == "billing"
        assert not transport.is_closed

    with openai.OpenAI(
        api_key="package-contract",
        base_url=endpoint,
        http_client=http.Client(transport=http.MockTransport(completion), trust_env=False),
    ) as client:
        wrapped = instructor.from_openai(client)
        assert isinstance(wrapped, instructor.Instructor)
        result = wrapped.chat.completions.create(
            model="offline-model",
            response_model=Result,
            messages=[{"role": "user", "content": "Return seven."}],
            max_retries=0,
        )
        answer = wrapped.responses.create(
            model="offline-model", input="Return seven.", response_model=Result, strict=False
        )
        assert isinstance(result, Result) and result.value == answer.value == 7
        with instructor.from_openai(client, mode=instructor.Mode.DECISIONS) as decisions:
            assert decisions.create(response_model=Route, input="Refund the duplicate charge.").team == "billing"

    async def check_async() -> None:
        async with openai.AsyncOpenAI(
            api_key="package-contract",
            base_url=endpoint,
            http_client=http.AsyncClient(transport=http.MockTransport(completion), trust_env=False),
        ) as client:
            wrapped = instructor.from_openai(client)
            assert isinstance(wrapped, instructor.AsyncInstructor)
            result = await wrapped.chat.completions.create(
                model="offline-model",
                response_model=Result,
                messages=[{"role": "user", "content": "Return seven."}],
                max_retries=0,
            )
            answer = await wrapped.responses.create(
                model="offline-model", input="Return seven.", response_model=Result, strict=False
            )
            assert isinstance(result, Result) and result.value == answer.value == 7
            async with instructor.from_openai(client, mode=instructor.Mode.DECISIONS) as decisions:
                decision = await decisions.create(response_model=Route, input="Refund the duplicate charge.")
                assert decision.team == "billing"

    asyncio.run(check_async())

    assert "anthropic" not in sys.modules


def check_anthropic() -> None:
    import anthropic

    http = importlib.import_module("httpx2")
    attempts = 0

    def completion(request: Any) -> Any:
        nonlocal attempts
        attempts += 1
        assert request.url.path == "/v1/messages"
        body = json.loads(request.content)
        assert body["tools"][0]["name"] == "Result"
        # Exercise validation, correction and cumulative usage with no network.
        value = "bad" if attempts % 2 else 7
        return http.Response(
            200,
            json={
                "id": "offline",
                "type": "message",
                "role": "assistant",
                "model": "offline",
                "stop_reason": "tool_use",
                "content": [{"type": "tool_use", "id": "1", "name": "Result", "input": {"value": value}}],
                "usage": {"input_tokens": 3, "output_tokens": 2},
            },
        )

    kwargs: dict[str, Any] = dict(
        model="offline",
        max_tokens=64,
        response_model=Result,
        messages=[{"role": "user", "content": "Return seven."}],
        context={"trace_id": 1},
        max_retries=1,
    )
    transport = http.MockTransport(completion)
    with anthropic.Anthropic(
        api_key="offline", http_client=http.Client(transport=transport, trust_env=False)
    ) as client:
        result = instructor.from_anthropic(client).create(**kwargs)
        assert result.value == 7 and result._total_usage.input_tokens == 6

    async def check_async() -> None:
        async with anthropic.AsyncAnthropic(
            api_key="offline", http_client=http.AsyncClient(transport=transport, trust_env=False)
        ) as client:
            result = await instructor.from_anthropic(client).create(**kwargs)
            assert result.value == 7 and result._total_usage.output_tokens == 4

    asyncio.run(check_async())
    assert attempts == 4
    assert "openai" not in sys.modules


async def check_native(provider: str) -> None:
    from instructor.v2.core.registry import mode_registry

    endpoint: instructor.RequestOptions = (
        {"api_host": "127.0.0.1:0"} if provider == "xai" else {"base_url": "https://offline.invalid"}
    )
    for asynchronous in (False, True):
        client = instructor.from_provider(
            f"{provider}/offline", api_key="test-key", async_client=asynchronous, **endpoint
        )
        assert isinstance(client, instructor.AsyncInstructor if asynchronous else instructor.Instructor)
        handlers = mode_registry.get_handlers(client.provider, client.mode)
        model, request = handlers.prepare(Result, {"messages": [{"role": "user", "content": "test"}]}, False)
        assert model and request
        close = getattr(client.client, "close", None) or getattr(client.client, "aclose", None)
        if close and inspect.isawaitable(closing := close()):
            await closing
    assert not {"openai", "anthropic"}.intersection(sys.modules)


if __name__ == "__main__":
    # Run in separate processes, including when both SDKs are installed.
    if sys.argv[1] == "core":
        core(sys.argv[2].split(","))
    elif sys.argv[1] == "openai":
        check_openai()
    elif sys.argv[1] == "native":
        asyncio.run(check_native(sys.argv[2]))
    elif sys.argv[1] == "anthropic":
        check_anthropic()
    else:
        raise ValueError(sys.argv[1])
    assert "instructor.v2.validation.async_validators" not in sys.modules
    from instructor.v2.core.response_model import prepare_response_model
    from instructor.v2.validation import async_field_validator

    class Late(Result):
        @async_field_validator("value")
        async def validate_later(cls, value: int) -> int:
            return value

    try:
        prepare_response_model(list[Late])
    except ValueError as exc:
        assert "Late.validate_later" in str(exc)
    else:
        raise AssertionError("Late validator registration must invalidate the shortcut")
    print(f"Installed-wheel {sys.argv[1:]} passed on Python {sys.version.split()[0]}")
