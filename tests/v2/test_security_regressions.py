"""Security boundaries exercised with real models, sockets and local HTTP."""

from __future__ import annotations

import socket
from collections.abc import Iterable
from functools import partial
from typing import Any, Union
from unittest.mock import patch

import pytest
from hypothesis import example, given, strategies as st
from pydantic import BaseModel, ValidationError, ValidationInfo, create_model, field_validator
from requests.adapters import HTTPAdapter

import instructor
from instructor.cache import AutoCache, load_cached_response, make_request_cache_key
from instructor.v2.core import remote
from instructor.v2.core.json import extract_json_from_codeblock
from instructor.v2.core.multimodal import PDF
from instructor.v2.core.response import process_response, process_response_async
from instructor.v2.core.response_model import prepare_response_model
from instructor.v2.providers.anthropic.multimodal import pdf_to_anthropic
from instructor.v2.validation.async_validators import async_field_validator, async_model_validator
from tests._http_server import QuietHandler, serve
from tests.coverage._openai import chat_completion
from tests.coverage._streams import collect_items, resolve
from tests.v2._answers import Value as Answer


class Marked(BaseModel):
    value: int

    @async_field_validator("value")
    async def check(cls, _value: int) -> int:
        raise ValueError("must never silently accept")


class Nested(BaseModel):
    answer: list[Marked]


class ModelMarked(BaseModel):
    value: int

    @async_model_validator()
    async def check(self):
        raise ValueError("must never silently accept")


answer = '{"value":1}'
messages = [{"role": "user", "content": "answer"}]


@pytest.fixture
async def local_provider(asynchronous, own_sdk):
    calls = []
    body = chat_completion(content=answer, usage=True).model_dump_json().encode()

    class Handler(QuietHandler):
        def do_POST(self):
            calls.append((self.path, self.headers["Authorization"], self.read_json()))
            self.send_json(body)

    with serve(Handler) as url:
        clients = []
        for _ in range(2):
            client = instructor.from_provider(
                "openai/local",
                base_url=url + "/v1",
                api_key="tenant-a",
                mode=instructor.Mode.JSON,
                async_client=asynchronous,
            )
            await own_sdk(client.client)
            clients.append(client)
        yield clients, calls


@given(st.text(max_size=40))
@example("alice")
def test_cache_identity_includes_provider_request_and_policy(account):
    from google.genai.types import GenerateContentConfig

    key = partial(
        make_request_cache_key,
        args=(),
        response_model=Answer,
        provider="genai",
        mode="json",
        namespace="tenant",
        context=None,
        strict=True,
        request={},
    )
    baseline = key()
    assert baseline is not None and key(request={"opaque": object()}) is None
    variants = {
        key(provider="cohere"),
        key(namespace="shared"),
        key(strict=False),
        key(context={}),
        key(args=(account,)),
    }
    assert len(variants) == 5 and variants.isdisjoint({None, baseline})
    for request in (
        lambda tenant: {"message": tenant},
        lambda tenant: {"config": {"system_instruction": tenant}},
        lambda tenant: {"config": GenerateContentConfig(system_instruction=tenant)},
        lambda tenant: {"extra_headers": {"X-Tenant": tenant}},
    ):
        first = key(request=request(account))
        assert first is not None and first == key(request=request(account))
        assert key(request=request(account + "!")) not in (None, first)
    assert key(request={"temperature": 0}) != key(request={"temperature": 1})


def test_cached_response_uses_context_and_strict():
    class Policy(BaseModel):
        value: int

        @field_validator("value")
        @classmethod
        def allowed(cls, value: int, info: ValidationInfo):
            if info.context and value > info.context["limit"]:
                raise ValueError("current policy rejects")
            return value

    cache = AutoCache()
    cache.set("numeric", '{"value":1}')
    assert load_cached_response(cache, "numeric", Policy, context={"limit": 2}) == Policy(value=1)
    with pytest.raises(ValidationError, match="current policy rejects"):
        load_cached_response(cache, "numeric", Policy, context={"limit": 0})
    cache.set("coercible", '{"value":"1"}')
    with pytest.raises(ValidationError):
        load_cached_response(cache, "coercible", Policy, strict=True)
    assert load_cached_response(cache, "coercible", Policy, strict=False) == Policy(value=1)


async def test_cache_isolation_across_requests_and_sdk_changes(local_provider, asynchronous):
    (first, second), calls = local_provider
    cache = AutoCache()

    async def ask(client=first, *, hit=False, **options):
        before = len(calls)
        response = await resolve(client.create(Answer, messages, cache=cache, **options), asynchronous)
        assert response.value == 1
        assert len(calls) == before + (not hit)
        assert not {"cache", "context", "cache_namespace"} & calls[-1][2].keys()

    await ask()
    await ask(hit=True)
    await ask(second)
    await ask(context={"tenant": "bob"})
    await ask(strict=False)
    await ask(temperature=0.7)
    await ask(cache_namespace="shared")
    await ask(second, cache_namespace="shared", hit=True)

    # Lossy JSON key coercion must never let one policy authenticate another.
    await ask(context={"policy": {1: "allowed"}})
    await ask(context={"policy": {"1": "allowed"}})
    await ask(context={"policy": {"1": "allowed"}}, hit=True)

    for policy in (("staff",), ["staff"]):
        await ask(context={"policy": policy})
        await ask(context={"policy": policy}, hit=True)

    first.client.api_key = "tenant-b"
    await ask()
    assert calls[-1][1] == "Bearer tenant-b"
    first.client.base_url = str(first.client.base_url) + "other-endpoint"
    await ask()
    assert calls[-1][0] == "/v1/other-endpoint/chat/completions"


@pytest.mark.parametrize("model", [Marked, Nested, ModelMarked, list[Marked], Iterable[Union[Marked, Answer]]])
def test_markers_fail_closed(model):
    with pytest.raises(ValueError, match="async validators are not supported"):
        prepare_response_model(model)


async def test_cache_rejects_marked_model(local_provider, asynchronous):
    (client, _), calls = local_provider
    cache = AutoCache()
    with patch.object(cache, "get", return_value='{"value":1}') as lookup:
        with pytest.raises(ValueError, match="async validators are not supported"):
            load_cached_response(cache, "key", Marked)
        for stream in (False, True):
            with pytest.raises(ValueError, match="async validators are not supported"):
                await resolve(client.create(Nested, messages, cache=cache, stream=stream), asynchronous)
        for create in (client.create_partial, client.create_iterable):
            with pytest.raises(ValueError, match="async validators are not supported"):
                await collect_items(create(messages=messages, response_model=Nested, cache=cache), asynchronous)
        lookup.assert_not_called()
    assert not calls


@pytest.mark.parametrize("connection", [remote._PublicHTTPConnection, remote._PublicHTTPSConnection])
@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1"])
def test_transport_rejects_private_before_any_http(connection, host):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        listener.settimeout(0.01)
        conn = connection(host, port=listener.getsockname()[1], timeout=1)
        with pytest.raises(remote.RemoteFetchError, match="non-public"):
            conn.request("GET", "/sensitive")
        with pytest.raises(socket.timeout):
            listener.accept()
        conn.close()


def test_session_mounts_public_transport():
    with remote._new_session() as session:
        for scheme, cls in (("http", remote._PublicHTTPConnection), ("https", remote._PublicHTTPSConnection)):
            adapter = session.get_adapter(f"{scheme}://example.com")
            assert isinstance(adapter, HTTPAdapter)
            pool = adapter.poolmanager.connection_from_url(f"{scheme}://example.com")
            assert pool.ConnectionCls is cls
        assert not session.trust_env


@pytest.mark.parametrize("source", ["HTTP://127.0.0.1/private.pdf", "HTTP://[::1]/private.pdf"])
def test_anthropic_pdf_fallback_rejects_private(source):
    with pytest.raises(remote.RemoteFetchError, match="non-public"):
        pdf_to_anthropic(PDF.from_url(source))


def test_anthropic_pdf_url_control():
    source = "https://example.com/document.pdf"
    result = pdf_to_anthropic(PDF.from_url(source))
    assert result["source"] == {"type": "url", "url": source}


def test_json_extraction_bounds_and_recovery():
    at_limit = "[" * 128 + "]" * 128
    assert extract_json_from_codeblock(at_limit) == at_limit
    with pytest.raises(ValueError, match="nesting"):
        extract_json_from_codeblock("[" * 129 + "]" * 129)
    # Decoder recursion limits vary by Python version; malformed input must
    # still be rejected by either the nesting or bounded-work guard.
    with pytest.raises(ValueError, match="nesting|malformed-input work limit"):
        extract_json_from_codeblock("[" * 2000)
    with pytest.raises(ValueError, match="character limit"):
        extract_json_from_codeblock("x" * (1024 * 1024 + 1))
    assert extract_json_from_codeblock('prose [broken {"value":1}') == '{"value":1}'
    assert extract_json_from_codeblock('{"nested":{"value":1}}') == '{"nested":{"value":1}}'
    assert extract_json_from_codeblock('{"value":0} then {"value":1}') == '{"value":1}'


def test_named_types_cannot_hide_validators():
    import typing
    from dataclasses import dataclass

    from typing_extensions import TypeAliasType, TypedDict, TypeVar

    @dataclass
    class Record:
        values: list[Marked]

    class Row(TypedDict):
        value: Marked

    T = TypeVar("T")
    Named = typing.NewType("Named", Marked)
    Bound = TypeVar("Bound", bound=Marked)
    Constraint = TypeVar("Constraint", Marked, int)
    Default = TypeVar("Default", default=Marked)
    hints: list[Any] = [Record, Row, Named, Bound, Constraint, Default]
    for alias in {TypeAliasType, getattr(typing, "TypeAliasType", TypeAliasType)}:
        hints.extend((alias("Alias", Marked), alias("Pair", tuple[Marked, T], type_params=(T,))[int]))
    for hint in hints:
        model = create_model("Outer", answer=(hint, ...))
        for source in (hint, model):
            with pytest.raises(ValueError, match="Marked.check.*async validators are not supported"):
                prepare_response_model(source)


async def test_direct_response_parser_rejects_markers(asynchronous):
    parse = process_response_async if asynchronous else process_response
    with pytest.raises(ValueError, match="async validators are not supported"):
        await resolve(
            parse(chat_completion(content=answer), response_model=Marked, stream=False, mode=instructor.Mode.JSON),
            asynchronous,
        )


async def test_xai_json_schema_rejects_markers(asynchronous):
    pytest.importorskip("xai_sdk")
    client = instructor.from_provider(
        "xai/grok-3", api_key="local", async_client=asynchronous, mode=instructor.Mode.JSON_SCHEMA
    )
    with pytest.raises(ValueError, match="async validators are not supported"):
        await resolve(client.create(response_model=Marked, messages=messages), asynchronous)


def test_json_recovers_final_object_after_unterminated_prose_string():
    text = '{"value":0} then [ "unclosed prose {"value":1}'
    assert extract_json_from_codeblock(text) == '{"value":1}'


def test_json_failed_decode_work_is_bounded():
    with pytest.raises(ValueError, match="work limit"):
        extract_json_from_codeblock("[broken " * 2000)
    # Multiple complete answers remain supported; only failed suffix scans
    # consume the defensive work allowance.
    assert extract_json_from_codeblock('{"value":1}' * 2000) == '{"value":1}'


def test_function_local_records_use_resolved_schema_and_recheck_after_rebuild(monkeypatch):
    from dataclasses import dataclass

    from instructor.v2.core.wire_schema import wire_schema

    class Local(BaseModel):
        number: int

    @dataclass
    class Record:
        item: Local

    class Envelope(BaseModel):
        metadata: Record

    prepare_response_model(Envelope)
    assert "Local" in wire_schema(Envelope)["$defs"]
    # Pydantic resolved the local reference. A marker added later must still be seen.
    monkeypatch.setattr(Local, "guard", Marked.check, raising=False)
    with pytest.raises(ValueError, match="Local.guard"):
        prepare_response_model(Envelope)
    Envelope.model_fields["metadata"].annotation = int
    Envelope.model_rebuild(force=True)
    prepare_response_model(Envelope)


def test_incomplete_model_still_checks_resolved_fields():
    from instructor.v2.core.utils import reject_async_validators

    fields: dict[str, Any] = {"guarded": (Marked, ...), "missing": ("NotYetDefined", ...)}
    pending = create_model("Pending", **fields)
    assert not pending.__pydantic_complete__
    with pytest.raises(ValueError, match="Marked.check"):
        reject_async_validators(pending)
