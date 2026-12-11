import os

import pytest

from instructor import from_anthropic
from instructor.models import _EXAMPLES
from tests._models import User, turn
from tests.coverage._streams import resolve

anthropic = pytest.importorskip("anthropic")


@pytest.fixture(autouse=True)
def bedrock_credentials():
    boto3 = pytest.importorskip("boto3")
    if boto3.Session(region_name=os.getenv("AWS_REGION_NAME")).get_credentials() is None:
        pytest.skip("AWS Bedrock credentials are unavailable")


@pytest.mark.llm
async def test_client_anthropic_bedrock_response(own_sdk, asynchronous):
    sdk = anthropic.AsyncAnthropicBedrock if asynchronous else anthropic.AnthropicBedrock
    raw = sdk(
        aws_access_key=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
        aws_session_token=os.getenv("AWS_SESSION_TOKEN"),
        aws_region=os.getenv("AWS_REGION_NAME"),
    )

    model = _EXAMPLES["bedrock"].removeprefix("bedrock/")
    client = from_anthropic(await own_sdk(raw), max_tokens=1000, model=model)
    answer = client.messages.create(response_model=User, messages=turn("Jason is 10"))
    user = await resolve(answer, asynchronous)
    assert (user.name, user.age) == ("Jason", 10)
