"""Responses methods preserve the same typed contract in both SDKs."""

from collections.abc import Iterable
from itertools import product

import pytest
from openai.types.responses import Response
from pydantic import BaseModel

import instructor
from tests.coverage._streams import collect_items, resolve
from tests.llm.test_openai.util import models


class UserProfile(BaseModel):
    name: str
    age: int
    bio: str


MODES = [instructor.Mode.RESPONSES_TOOLS, instructor.Mode.RESPONSES_TOOLS_WITH_INBUILT_TOOLS]
PROMPT = "Generate a profile for a user named John who is 30 years old"


@pytest.fixture(params=list(product(models, MODES)))
def responses(sdk, request):
    model, mode = request.param
    return instructor.from_openai(sdk, model=model, mode=mode).responses


@pytest.mark.parametrize("raw", [False, True])
async def test_profile_with_or_without_completion(responses, asynchronous, raw):
    method = responses.create_with_completion if raw else responses.create
    profile = await resolve(method(input=PROMPT, response_model=UserProfile), asynchronous)
    if raw:
        profile, completion = profile
        assert isinstance(completion, Response)
    assert isinstance(profile, UserProfile)
    assert (profile.name, profile.age) == ("John", 30)


@pytest.mark.parametrize("explicit", [False, True])
async def test_profiles_from_an_iterable_annotation_or_method(responses, asynchronous, explicit):
    prompt = "Generate three fake profiles"
    result = (
        responses.create_iterable(input=prompt, response_model=UserProfile)
        if explicit
        else responses.create(input=prompt, response_model=Iterable[UserProfile])
    )
    profiles = await collect_items(await resolve(result, asynchronous), asynchronous)
    assert len(profiles) == 3
    assert all(isinstance(profile, UserProfile) for profile in profiles)


async def test_profile_partial_updates_end_with_the_requested_user(responses, asynchronous):
    stream = responses.create_partial(input=PROMPT, response_model=UserProfile)
    updates = await collect_items(stream, asynchronous)
    assert updates and all(isinstance(profile, UserProfile) for profile in updates)
    assert (updates[-1].name, updates[-1].age) == ("John", 30)
