"""Cache identity must preserve typed mapping keys in validation context."""

from __future__ import annotations

import json
from collections.abc import Callable
from functools import partial
from types import SimpleNamespace
from typing import Any

import pytest
from hypothesis import given, strategies as st
from pydantic import BaseModel, SecretStr

from instructor.cache import AutoCache, client_cache_identity, make_cache_key, make_request_cache_key
from tests._models import Answer
from tests.coverage._openai import value_reply


def key(context: dict[str, Any] | None = None, *, model: str = "local", client=None, **request) -> str | None:
    return make_request_cache_key(
        request={"model": model, **request},
        client_identity=client,
        args=(),
        response_model=Answer,
        provider="openai",
        mode="json",
        namespace="contract",
        context=context,
        strict=True,
    )


@given(
    st.integers() | st.booleans() | st.none() | st.floats(allow_infinity=False, allow_nan=False), st.text(max_size=32)
)
def test_nonstring_keys_never_alias_json_keys(mapping_key, prompt):
    """24752a62, 1c16044e. Neither lossy context keys nor distinct system prompts can share an entry."""
    typed = {mapping_key: "allowed"}
    for policy in (typed, [typed], (typed,)):
        assert key({"policy": policy}, system=prompt) is None
        context = {"policy": json.loads(json.dumps(policy))}
        safe = key(context, system=prompt)
        assert safe and key(context, system=prompt + "!") not in (None, safe)


@given(st.lists(st.integers(), max_size=12), st.text())
def test_policy_identity_preserves_sequence_types_but_ignores_mapping_order(items, account):
    variants = [items, tuple(items), ["tuple", items], {"tuple": items}]
    identities = {key({"policy": [value], "account": account}) for value in variants}
    assert None not in identities and len(identities) == len(variants)
    assert key({"account": account, "policy": [items]}) == key({"policy": [items], "account": account})


@pytest.mark.parametrize("value", [object(), Answer(value=1), float("nan"), float("inf"), "\ud83d\ude00"])
def test_opaque_and_lossy_context_bypasses_cache(value):
    assert key({"policy": value}) is None


@given(st.integers(0x10000, 0x10FFFF))
def test_wire_codepoint_cannot_collide_with_literal_surrogates(point):
    symbol = chr(point)
    high, low = divmod(point - 0x10000, 1024)
    invalid = chr(0xD800 + high) + chr(0xDC00 + low)
    assert json.dumps(symbol) == json.dumps(invalid)
    assert key(model=symbol) is not None
    assert key(model=invalid) is None
    assert make_cache_key(messages=[symbol], model=None, response_model=None)
    with pytest.raises(UnicodeError):
        make_cache_key(messages=[invalid], model=None, response_model=None)


class Credentials(BaseModel):
    token: SecretStr


@given(st.text(min_size=1))
def test_masked_sdk_credentials_bypass_the_cache(token):
    sdk = SimpleNamespace(_credentials=Credentials(token=SecretStr(token)))
    assert key(client=client_cache_identity(sdk)) is None


def test_native_http_options_track_header_changes():
    types = pytest.importorskip("google.genai.types")
    options = types.HttpOptions(headers={"X-Tenant": "one"})
    sdk = SimpleNamespace(_http_options=options)
    first = key(client=client_cache_identity(sdk))
    assert first is not None
    options.headers["X-Tenant"] = "two"
    assert key(client=client_cache_identity(sdk)) not in (first, None)


def test_cyclic_context_bypasses_cache() -> None:
    context: dict[str, Any] = {}
    context["self"] = context
    assert key(context) is None


@given(st.lists(st.booleans(), max_size=8), st.text(max_size=32))
def test_sdk_key_rotation_through_adapters(adapters: list[bool], token: str):
    """5ea35cdb, 3e994d07. Credentials stay visible through nested async and partial wrappers."""
    from instructor.v2.providers._clients import as_async

    class Client:
        api_key = token

        def send(self, **_kwargs):
            pass

    sdk = Client()
    func: Callable[..., Any] = sdk.send
    for asynchronous in adapters:
        func = as_async(func) if asynchronous else partial(func, tenant="a")
    first = key(client_cache_identity(func))
    assert first is not None
    sdk.api_key = token + "!"
    assert key(client_cache_identity(func)) not in (None, first)
    sdk.api_key = token
    assert key(client_cache_identity(func)) == first


def test_incomplete_client_identities_bypass_cache():
    def empty_cell():
        owner = object()
        return lambda: owner

    closure = empty_cell()
    del closure.__closure__[0].cell_contents
    assert key(client_cache_identity(closure)) is None
    client = SimpleNamespace(api_key="key")
    client._client = client
    assert key(client_cache_identity(client)) is not None
    for _ in range(129):
        client = SimpleNamespace(_client=client)
    assert key(client_cache_identity(client)) is None


async def test_shared_cache_follows_the_owner_of_an_adapted_method():
    from instructor import Mode, from_litellm
    from instructor.v2.providers._clients import as_async

    class Client:
        api_key = "first"
        calls = 0

        def send(self, **_options):
            self.calls += 1
            return value_reply(self.calls)

    sdk = Client()
    cache = AutoCache()
    wrapped = from_litellm(as_async(partial(sdk.send)), mode=Mode.JSON)
    values = []
    for account in ["first", "second", "first", "second"]:
        sdk.api_key = account
        answer = await wrapped.create(response_model=Answer, messages=[], cache=cache, cache_namespace="shared")
        values.append(answer.value)
    assert values == [1, 2, 1, 2]
    assert sdk.calls == 2


@given(st.text())
def test_partial_client_identity_is_separate_from_json_kwargs(token):
    def send(**kwargs):
        pass

    def identify(client):
        return key(client_cache_identity(partial(send, client=client)))

    sdk = SimpleNamespace(api_key=token)
    identity = identify(sdk)
    assert identity not in (None, identify({"api_key": token}))
    sdk.api_key += "!"
    assert identify(sdk) not in (None, identity)
    assert identify(object()) is None


@given(st.integers())
async def test_explicit_async_adapter_awaits_a_regular_function_returning_a_coroutine(value: int):
    """88cef707. The adapter must await the provider before response parsing begins."""
    from instructor import Mode, from_litellm

    async def reply():
        return value_reply(value)

    client = from_litellm(lambda **_: reply(), mode=Mode.JSON, async_client=True)
    assert (await client.create(Answer, [], max_retries=0)).value == value
