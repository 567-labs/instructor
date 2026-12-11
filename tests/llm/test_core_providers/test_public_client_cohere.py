import os

import pytest
from pydantic import BaseModel, Field

import instructor
from tests._models import User, turn
from tests.coverage._streams import resolve

BAND_PROMPT = """\
    Given the following text, create a Group object for 'The Beatles' band

    Text:
    The Beatles were an English rock band formed in Liverpool in 1960. With a line-up comprising John Lennon, Paul McCartney, George Harrison and Ringo Starr, they are regarded as the most influential band of all time. The group were integral to the development of 1960s counterculture and popular music's recognition as an art form.
    """

pytestmark = pytest.mark.skipif(not os.getenv("COHERE_API_KEY"), reason="COHERE_API_KEY is unavailable")


@pytest.fixture
async def client(asynchronous, own_sdk):
    cohere = pytest.importorskip("cohere")
    cls = cohere.AsyncClientV2 if asynchronous else cohere.ClientV2
    sdk = await own_sdk(cls(api_key=os.environ["COHERE_API_KEY"]))
    return instructor.from_cohere(sdk, max_tokens=1000, model="command-a-03-2025")


@pytest.mark.parametrize("asynchronous", [False])
def test_client_cohere_response(client):
    user = client.messages.create(User, turn("Jason is 10"), temperature=0)
    assert isinstance(user, User) and (user.name, user.age) == ("Jason", 10)


async def test_client_cohere_response_with_nested_classes(client, asynchronous):
    class Person(BaseModel):
        name: str = Field(description="name of the person")
        country_of_origin: str = Field(description="country of origin of the person")

    class Group(BaseModel):
        group_name: str = Field(description="name of the group")
        members: list[Person] = Field(description="list of members in the group")

    result = client.messages.create(Group, turn(BAND_PROMPT), temperature=0)
    group = await resolve(result, asynchronous)
    assert isinstance(group, Group) and group.group_name == "The Beatles"
    assert [member.name for member in group.members] == [
        "John Lennon",
        "Paul McCartney",
        "George Harrison",
        "Ringo Starr",
    ]
