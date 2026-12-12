import functools
import inspect

import pytest
from hypothesis import given, strategies as st
from openai import AsyncOpenAI, OpenAI

import instructor
from instructor.utils import is_async
from tests.coverage._openai import chat_completion
from tests.coverage._streams import resolve
from tests.v2._answers import User


@given(mode=st.sampled_from([instructor.Mode.TOOLS, instructor.Mode.JSON, instructor.Mode.MD_JSON]))
async def test_in_place_patch_uses_create_and_preserves_async_protocol(asynchronous, mode):
    """1ec9114d, 3d2035bb. Both patched SDKs expose chat.completions.create with their original call style."""
    sdk = (AsyncOpenAI if asynchronous else OpenAI)(api_key="test-key")
    try:
        original = sdk.chat.completions.create
        if isinstance(sdk, AsyncOpenAI):
            with pytest.warns(DeprecationWarning, match="apatch is deprecated, use patch instead") as warnings:
                assert instructor.apatch(sdk, mode=mode) is sdk  # ty: ignore[deprecated]
            assert len(warnings) == 1 and warnings[0].filename == __file__
        else:
            assert instructor.patch(sdk, original, mode) is sdk
        create = sdk.chat.completions.create
        assert getattr(create, "__wrapped__", None) == original
        assert inspect.iscoroutinefunction(create) == asynchronous
    finally:
        await resolve(sdk.close(), asynchronous)


def forward(func):
    @functools.wraps(func)
    def wrapper(**kwargs):
        return func(**kwargs)

    return wrapper


@given(st.text(max_size=40), st.booleans(), st.lists(st.booleans(), max_size=10))
async def test_patch_follows_wrapped_functions_and_instances(asynchronous, name, instance, layers):
    """4de58fd1, 0f1f9bc9, 9aedf730. A partial or wrapper must never send a coroutine to the sync parser."""
    calls = []

    def send(**kwargs):
        calls.append(kwargs)
        return chat_completion(content=User(name=name).model_dump_json())

    async def asend(**kwargs):
        return send(**kwargs)

    class Sync:
        def __call__(self, **kwargs):
            return send(**kwargs)

    class Async:
        async def __call__(self, **kwargs):
            return send(**kwargs)

    assert not is_async(Async)
    func = (Async() if asynchronous else Sync()) if instance else (asend if asynchronous else send)
    for use_partial in layers:
        func = functools.partial(func) if use_partial else forward(func)
    assert is_async(func) is asynchronous
    wrapped = instructor.patch(create=func, mode=instructor.Mode.JSON)
    assert inspect.iscoroutinefunction(wrapped) is asynchronous
    user = await resolve(wrapped(response_model=User, messages=[], model="local"), asynchronous)
    assert isinstance(user, User) and user.name == name
    assert len(calls) == 1


def test_partial_sync_callable_stays_sync():
    assert not is_async(functools.partial(str, encoding="utf-8"))


def test_cyclic_wrapped_callable_stays_sync():
    def create():
        pass

    functools.update_wrapper(create, create)
    assert not is_async(create)
