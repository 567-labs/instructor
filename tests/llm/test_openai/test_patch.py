from itertools import product

import pytest
from openai.types.chat import ChatCompletion
from pydantic import BaseModel, field_validator
from typing_extensions import TypedDict

import instructor
from tests.coverage._streams import resolve

from .util import models, modes


class UserExtract(BaseModel):
    name: str
    age: int


class UserExtractTypedDict(TypedDict):
    name: str
    age: int


class UppercaseUser(UserExtract):
    @field_validator("name")
    @classmethod
    def require_uppercase(cls, value: str) -> str:
        if value != value.upper():
            raise ValueError("Name must be in uppercase.")
        return value


@pytest.mark.parametrize("model, mode", product(models, modes))
@pytest.mark.parametrize(
    "schema,asynchronous", [*product([UserExtract, UppercaseUser], [False, True]), (UserExtractTypedDict, False)]
)
async def test_patch_validates_fields_and_retains_raw_completion(sdk, asynchronous, schema, model, mode):
    if mode in {instructor.Mode.RESPONSES_TOOLS, instructor.Mode.RESPONSES_TOOLS_WITH_INBUILT_TOOLS}:
        pytest.skip("Chat completion contract")
    client = instructor.patch(sdk, mode=mode)
    reply = client.chat.completions.create(
        model=model,
        reasoning_effort="none",
        response_model=schema,
        max_retries=2,
        messages=[{"role": "user", "content": "Extract jason is 25 years old"}],
    )
    result = await resolve(reply, asynchronous)
    assert isinstance(result, BaseModel if schema is UserExtractTypedDict else schema)
    assert (result.name.lower(), result.age) == ("jason", 25)
    if schema is UppercaseUser:
        assert result.name == "JASON"
    assert isinstance(result._raw_response, ChatCompletion)
    ChatCompletion.model_validate(result._raw_response.model_dump())
