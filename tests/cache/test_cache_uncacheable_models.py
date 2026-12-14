"""When caching cannot round-trip a result, warn without logging the result."""

import logging

import pytest

from instructor import Mode, Provider
from instructor.cache import AutoCache
from instructor.v2.core.patch import patch
from tests.coverage._openai import chat_completion, tool_call
from tests.coverage._streams import mock_call, resolve
from tests.v2._answers import User

USER = User(name="private-result")


@pytest.mark.parametrize(
    "model, payload, expected, warning",
    [
        (User, USER.model_dump(), USER, ()),
        (list[User], {"tasks": [USER.model_dump()]}, [USER], ("list[", "User]", "ListResponse")),
        (str, {"content": USER.name}, USER.name, ("str",)),
    ],
)
async def test_store_only_restorable_results(asynchronous, caplog, model, payload, expected, warning):
    def reply(**kwargs):
        name = kwargs["tools"][0]["function"]["name"]
        return chat_completion(tool_calls=[tool_call(name, payload)], usage=True)

    send = mock_call(asynchronous, spec_set=[], side_effect=reply)
    create = patch(create=send, mode=Mode.TOOLS, provider=Provider.OPENAI)
    cache = AutoCache()
    with caplog.at_level(logging.WARNING, logger="instructor.v2"):
        for _ in range(2):
            result = create(messages=[{"role": "user", "content": "hi"}], response_model=model, cache=cache)
            answer = await resolve(result, asynchronous)
            assert isinstance(answer, type(expected))
            if isinstance(answer, User):
                assert answer.model_dump() == expected.model_dump()
            else:
                assert answer == expected
    assert send.call_count == 1 + bool(warning)
    assert bool(cache._cache) != bool(warning)
    notices = [r.getMessage() for r in caplog.records if r.name == "instructor.v2" and r.levelno >= logging.WARNING]
    assert all(USER.name not in text for text in notices)
    assert any("Caching is not supported" in text for text in notices) == bool(warning)
    assert all(part in " ".join(notices) for part in warning)
