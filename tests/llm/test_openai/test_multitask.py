from collections.abc import Iterable
from itertools import product

import pytest

import instructor
from tests._models import User
from tests.coverage._streams import collect_items, resolve

from .util import models, modes


@pytest.mark.parametrize("model, mode", product(models, modes))
@pytest.mark.parametrize("stream", [False, True])
async def test_multi_user(sdk, asynchronous, stream, model, mode):
    if asynchronous and not stream:
        # Exercise the patched SDK directly. AsyncInstructor treats Iterable as a stream.
        async def responses(messages, **kwargs):
            return await sdk.responses.create(input=messages, **kwargs)

        create = (
            responses
            if mode in {instructor.Mode.RESPONSES_TOOLS, instructor.Mode.RESPONSES_TOOLS_WITH_INBUILT_TOOLS}
            else sdk.chat.completions.create
        )
        client = instructor.patch(sdk, create=create, mode=mode)
    else:
        client = instructor.from_openai(sdk, mode=mode)

    reply = client.chat.completions.create(
        model=model,
        reasoning_effort="none",
        response_model=Iterable[User],
        messages=[
            {"role": "system", "content": "Extract every person's name and age in the order given."},
            {"role": "user", "content": "Jason is 20, Sarah is 30"},
        ],
        stream=stream,
        max_completion_tokens=1000,
        **({"temperature": 0} if asynchronous else {}),
    )
    users = await collect_items(await resolve(reply, asynchronous), asynchronous and stream)
    assert [(user.name, user.age) for user in users] == [("Jason", 20), ("Sarah", 30)]
