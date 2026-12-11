import os

import pytest

import instructor
from tests._models import User, turn

pytestmark = pytest.mark.skipif(not os.getenv("MISTRAL_API_KEY"), reason="MISTRAL_API_KEY is unavailable")


@pytest.mark.parametrize("raw", [False, True])
def test_mistral_messages(raw):
    from instructor.v2.providers.mistral.client import Mistral

    assert Mistral is not None
    with Mistral(api_key=os.environ["MISTRAL_API_KEY"]) as sdk:
        client = instructor.from_mistral(sdk, max_tokens=1000, model="mistral-large-latest")
        messages = turn("Jason is 10")
        if raw:
            user, response = client.messages.create_with_completion(messages, User, temperature=0)
            assert response is not None and getattr(user, "_raw_response", None) is response
        else:
            user = client.messages.create(User, messages, temperature=0)
        assert isinstance(user, User) and (user.name, user.age) == ("Jason", 10)
